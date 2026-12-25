//! Expert thermodynamic cycle solver:
//! - Rankine Steam Power Cycle (Simple, Superheat, Reheat)
//! - Brayton Gas Turbine Cycle (Simple & Recuperated)
//! - Vapor-Compression Refrigeration & Heat Pump (Subcritical & Transcritical CO2)
//! - Otto & Diesel Internal Combustion Engine Cycles (Real-gas variable `cp(T)`)
//! - Stirling Regenerative Cycle
//!
//! Includes 1st-Law performance, 2nd-Law Exergy Destruction per component, and continuous process trajectories.

use serde::{Deserialize, Serialize};

use crate::fluids::{
    saturation_at_p, saturation_dome, saturation_pressure, state_ph, state_ps, state_pt, state_tv,
    state_vs, state_vu, FluidKind, FluidState, Phase, ThermoError, T0_DEAD_K,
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
    /// Cutoff ratio `r_c` (Diesel, typically 1.5..3.0); injection ends earlier at `t_high_k`.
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
    /// Inputs that had to be changed to a usable value, and other cautions (Korean).
    #[serde(default)]
    pub warnings_ko: Vec<String>,
    /// Same as `warnings_ko`, in English.
    #[serde(default)]
    pub warnings_en: Vec<String>,
    /// Plain-language engineering summary in Korean.
    pub summary_ko: String,
    /// Plain-language engineering summary in English.
    pub summary_en: String,
}

/// Solves the configured thermodynamic cycle and generates full diagram curves.
///
/// Inputs outside the range a cycle can work in are moved to the nearest usable value; every such
/// change is listed in `warnings_ko` / `warnings_en` and repeated in the summaries.
pub fn solve_cycle(cfg: &CycleConfig) -> Result<CycleResult, ThermoError> {
    Ok(solve_cycle_with(cfg, true)?.0)
}

/// Returns the result and the number of inputs that had to be limited. `curves = false` skips the
/// diagram curves (process legs and saturation dome) for sweeps.
fn solve_cycle_with(cfg: &CycleConfig, curves: bool) -> Result<(CycleResult, usize), ThermoError> {
    for (name, value) in [
        ("mass_flow_kg_s", cfg.mass_flow_kg_s),
        ("p_high_pa", cfg.p_high_pa),
        ("p_low_pa", cfg.p_low_pa),
        ("t_high_k", cfg.t_high_k),
        ("t_low_k", cfg.t_low_k),
        ("eta_turbine", cfg.eta_turbine),
        ("eta_compressor", cfg.eta_compressor),
        ("regenerator_effectiveness", cfg.regenerator_effectiveness),
        ("superheat_k", cfg.superheat_k),
        ("subcooling_k", cfg.subcooling_k),
        ("compression_ratio", cfg.compression_ratio),
        ("cutoff_ratio", cfg.cutoff_ratio),
        ("flight_mach", cfg.flight_mach),
        ("t_source_k", cfg.t_source_k),
        ("t_sink_k", cfg.t_sink_k),
    ] {
        if !value.is_finite() {
            return Err(ThermoError::ConvergenceFailed(format!(
                "사이클 입력값 {name} = {value} (non-finite cycle input)"
            )));
        }
    }
    let mut ctx = Solver {
        curves,
        ..Solver::default()
    };
    let mut res = match cfg.kind {
        CycleKind::Rankine => solve_rankine(cfg, &mut ctx),
        CycleKind::Brayton => solve_brayton(cfg, &mut ctx),
        CycleKind::Turbojet => solve_turbojet(cfg, &mut ctx),
        CycleKind::CombinedCycle => solve_combined_cycle(cfg, &mut ctx),
        CycleKind::SupercriticalCo2 => solve_sco2_brayton(cfg, &mut ctx),
        CycleKind::OrganicRankine => solve_organic_rankine(cfg, &mut ctx),
        CycleKind::VaporCompression => solve_vcc(cfg, &mut ctx),
        CycleKind::Otto => solve_otto(cfg, &mut ctx),
        CycleKind::Diesel => solve_diesel(cfg, &mut ctx),
        CycleKind::Stirling => solve_stirling(cfg, &mut ctx),
    }?;
    if res.net_power_w <= 0.0 && cfg.kind != CycleKind::VaporCompression {
        ctx.warn(
            "순 출력이 0 이하입니다 (압축 동력이 팽창 출력을 초과)".into(),
            "Net power is not positive (compression consumes all expansion work)".into(),
        );
    }
    if !ctx.ko.is_empty() {
        res.summary_ko += &format!(" | ⚠ {}", ctx.ko.join("; "));
        res.summary_en += &format!(" | ⚠ {}", ctx.en.join("; "));
    }
    res.warnings_ko = ctx.ko;
    res.warnings_en = ctx.en;
    Ok((res, ctx.limited))
}

/// How a limited input is printed.
#[derive(Clone, Copy)]
enum Unit {
    Pressure,
    Temperature,
    Plain,
}

impl Unit {
    fn show(self, v: f64) -> String {
        match self {
            Unit::Pressure => format!("{:.1} kPa", v * 1e-3),
            Unit::Temperature => format!("{:.1} °C", v - 273.15),
            Unit::Plain => format!("{v:.3}"),
        }
    }
}

/// Collects the input changes made by a cycle solver and samples the diagram curves.
#[derive(Default)]
struct Solver {
    curves: bool,
    /// Number of inputs changed by `limit`.
    limited: usize,
    ko: Vec<String>,
    en: Vec<String>,
}

impl Solver {
    fn warn(&mut self, ko: String, en: String) {
        if !self.ko.contains(&ko) {
            self.ko.push(ko);
            self.en.push(en);
        }
    }

    /// Limits `v` to `lo..=hi` and reports the change.
    fn limit(&mut self, (ko, en): (&str, &str), unit: Unit, v: f64, lo: f64, hi: f64) -> f64 {
        let used = v.min(hi).max(lo);
        if (used - v).abs() > 1e-9 * v.abs().max(1.0) {
            self.limited += 1;
            let (from, to) = (unit.show(v), unit.show(used));
            self.warn(
                format!("{ko} {from} → {to} (계산 가능한 값으로 조정)"),
                format!("{en} {from} → {to} (adjusted to a usable value)"),
            );
        }
        used
    }

    fn expect_gas(&mut self, st: &FluidState) {
        if st.phase == Phase::SubcooledLiquid {
            self.warn(
                "입구 상태가 액체입니다 (가스 사이클로 해석할 수 없는 조건)".into(),
                "The inlet state is liquid (not a gas-cycle condition)".into(),
            );
        }
    }

    fn mass_flow(&mut self, cfg: &CycleConfig) -> f64 {
        self.limit(
            ("질량유량", "Mass flow"),
            Unit::Plain,
            cfg.mass_flow_kg_s,
            1e-5,
            f64::MAX,
        )
    }

    /// Isentropic efficiencies `(compressor / pump, turbine / expander)`.
    fn efficiencies(&mut self, cfg: &CycleConfig) -> (f64, f64) {
        (
            self.limit(
                ("압축기/펌프 효율", "Compressor/pump efficiency"),
                Unit::Plain,
                cfg.eta_compressor,
                0.2,
                1.0,
            ),
            self.limit(
                ("터빈/팽창기 효율", "Turbine/expander efficiency"),
                Unit::Plain,
                cfg.eta_turbine,
                0.2,
                1.0,
            ),
        )
    }

    fn effectiveness(&mut self, cfg: &CycleConfig) -> f64 {
        self.limit(
            ("재생기 효율", "Regenerator effectiveness"),
            Unit::Plain,
            cfg.regenerator_effectiveness,
            0.0,
            0.98,
        )
    }

    /// Heat can only flow into the cycle from a reservoir at least as hot as the fluid it heats.
    fn source(&mut self, cfg: &CycleConfig, t_fluid_max: f64) -> f64 {
        let name = ("열원 온도", "Heat-source temperature");
        self.reservoir(name, cfg.t_source_k, t_fluid_max - 0.05, f64::MAX)
    }

    /// Heat can only leave the cycle to a reservoir at most as warm as the fluid it cools.
    fn sink(&mut self, cfg: &CycleConfig, t_fluid_min: f64) -> f64 {
        let name = ("방열원 온도", "Heat-sink temperature");
        self.reservoir(name, cfg.t_sink_k, 1.0, t_fluid_min + 0.05)
    }

    fn reservoir(&mut self, name: (&str, &str), t: f64, lo: f64, hi: f64) -> f64 {
        self.limit(name, Unit::Temperature, t, lo, hi)
    }

    /// Straight line in `(P, h)`: isobaric heat exchange or an isenthalpic throttle.
    fn isobar(&self, f: FluidKind, a: (f64, f64), b: (f64, f64), n: usize) -> Vec<FluidState> {
        self.sample(n, |x| {
            state_ph(f, a.0 + x * (b.0 - a.0), a.1 + x * (b.1 - a.1))
        })
    }

    /// Compression / expansion with the entropy growing linearly in `ln P`.
    fn polytropic(&self, a: &FluidState, b: &FluidState, n: usize) -> Vec<FluidState> {
        self.sample(n, |x| {
            let ln_p = a.p_pa.ln() + x * (b.p_pa.ln() - a.p_pa.ln());
            state_ps(
                a.fluid,
                ln_p.exp(),
                a.s_j_kg_k + x * (b.s_j_kg_k - a.s_j_kg_k),
            )
        })
    }

    fn isentrope(&self, a: &FluidState, p_end: f64, n: usize) -> Vec<FluidState> {
        self.sample(n, |x| {
            let ln_p = a.p_pa.ln() + x * (p_end.ln() - a.p_pa.ln());
            state_ps(a.fluid, ln_p.exp(), a.s_j_kg_k)
        })
    }

    fn isochor(&self, a: &FluidState, b: &FluidState, n: usize) -> Vec<FluidState> {
        self.sample(n, |x| {
            state_tv(a.fluid, a.t_k + x * (b.t_k - a.t_k), a.v_m3_kg)
        })
    }

    fn isotherm(&self, a: &FluidState, b: &FluidState, n: usize) -> Vec<FluidState> {
        self.sample(n, |x| {
            state_tv(a.fluid, a.t_k, a.v_m3_kg * (b.v_m3_kg / a.v_m3_kg).powf(x))
        })
    }

    fn sample(
        &self,
        n: usize,
        state: impl Fn(f64) -> Result<FluidState, ThermoError>,
    ) -> Vec<FluidState> {
        if !self.curves {
            return Vec::new();
        }
        (0..=n)
            .filter_map(|i| state(i as f64 / n as f64).ok())
            .collect()
    }

    fn dome(&self, f: FluidKind, n: usize) -> (Vec<FluidState>, Vec<FluidState>) {
        if self.curves {
            saturation_dome(f, n)
        } else {
            (Vec::new(), Vec::new())
        }
    }
}

fn point(index: usize, ko: &str, en: &str, state: &FluidState) -> CycleStatePoint {
    CycleStatePoint {
        index,
        name_ko: ko.into(),
        name_en: en.into(),
        state: state.clone(),
    }
}

fn leg(label: &str, points: Vec<FluidState>, ideal_points: Vec<FluidState>) -> ProcessLeg {
    ProcessLeg {
        label: label.into(),
        points,
        ideal_points,
    }
}

/// Energy balance entry; `s_gen_w_k` is the entropy generation rate [W/K] of the component including
/// the reservoir it exchanges heat with, so the destroyed exergy is `T0 · S_gen` (Gouy-Stodola).
///
/// The value is deliberately not clipped at zero: a negative entry would mean a 2nd-law violation.
fn balance(
    ko: impl Into<String>,
    en: impl Into<String>,
    q_dot_w: f64,
    w_dot_w: f64,
    t0_k: f64,
    s_gen_w_k: f64,
) -> ComponentBalance {
    ComponentBalance {
        name_ko: ko.into(),
        name_en: en.into(),
        q_dot_w,
        w_dot_w,
        exergy_destruction_w: t0_k * s_gen_w_k,
    }
}

/// Adiabatic compression from `a` to `p` with isentropic efficiency `eta`.
fn compress(a: &FluidState, p: f64, eta: f64) -> Result<FluidState, ThermoError> {
    let ideal = state_ps(a.fluid, p, a.s_j_kg_k)?;
    state_ph(a.fluid, p, a.h_j_kg + (ideal.h_j_kg - a.h_j_kg) / eta)
}

/// Adiabatic expansion from `a` to `p` with isentropic efficiency `eta`.
fn expand(a: &FluidState, p: f64, eta: f64) -> Result<FluidState, ThermoError> {
    let ideal = state_ps(a.fluid, p, a.s_j_kg_k)?;
    state_ph(a.fluid, p, a.h_j_kg - eta * (a.h_j_kg - ideal.h_j_kg))
}

/// Pressure on the isentrope through `a` where the enthalpy equals `h_target` (`dh = v dp`).
fn isentropic_pressure(a: &FluidState, h_target: f64) -> Result<f64, ThermoError> {
    let mut st = a.clone();
    for _ in 0..60 {
        let step = ((h_target - st.h_j_kg) / (st.v_m3_kg * st.p_pa)).clamp(-1.0, 1.0);
        if step.abs() < 1e-11 {
            return Ok(st.p_pa);
        }
        st = state_ps(a.fluid, st.p_pa * step.exp(), a.s_j_kg_k)?;
    }
    Err(ThermoError::ConvergenceFailed(
        "등엔트로피 압력 (isentropic pressure)".into(),
    ))
}

/// Largest heat [J/kg] a counter-flow exchanger with equal mass flows can move from `hot` to `cold`
/// without a temperature cross anywhere inside it.
///
/// For any pinch temperature `T` the heat is bounded by what the hot stream releases above `T` plus
/// what the cold stream absorbs below `T`; the end points reproduce the usual `min(ΔH_hot, ΔH_cold)`.
/// `t_floor` keeps the hot stream above its dew point.
fn counterflow_heat_limit(
    hot: &FluidState,
    cold: &FluidState,
    t_floor: f64,
) -> Result<f64, ThermoError> {
    const N: usize = 24;
    let f = hot.fluid;
    let (lo, hi) = (cold.t_k.max(t_floor), hot.t_k);
    if hi <= lo || hot.quality.is_some() {
        return Ok(0.0);
    }
    let bound = |t: f64| -> Result<f64, ThermoError> {
        let released = hot.h_j_kg - state_pt(f, hot.p_pa, t)?.h_j_kg;
        Ok(released + state_pt(f, cold.p_pa, t)?.h_j_kg - cold.h_j_kg)
    };
    let at = |i: usize| lo + (hi - lo) * i as f64 / N as f64;
    let (mut best, mut i_best) = (f64::INFINITY, 0);
    for i in 0..=N {
        let q = bound(at(i))?;
        if q < best {
            (best, i_best) = (q, i);
        }
    }
    if i_best > 0 && i_best < N {
        let (mut a, mut b) = (at(i_best - 1), at(i_best + 1));
        for _ in 0..24 {
            let (x1, x2) = (b - 0.618_034 * (b - a), a + 0.618_034 * (b - a));
            let (q1, q2) = (bound(x1)?, bound(x2)?);
            best = best.min(q1).min(q2);
            if q1 < q2 {
                b = x2;
            } else {
                a = x1;
            }
        }
    }
    // A boiling cold stream pinches at its bubble point.
    if let Ok(sat) = saturation_at_p(f, cold.p_pa) {
        if sat.t_sat_k > lo && sat.t_sat_k < hi {
            let released = hot.h_j_kg - state_pt(f, hot.p_pa, sat.t_sat_k)?.h_j_kg;
            best = best.min(released + sat.liquid.h_j_kg - cold.h_j_kg);
        }
    }
    Ok(best.max(0.0))
}

/// Condenser / evaporator saturation state, or `None` when the pressure is supercritical.
fn saturation_if_subcritical(
    f: FluidKind,
    p: f64,
) -> Result<Option<crate::fluids::SaturationPair>, ThermoError> {
    match saturation_at_p(f, p) {
        Ok(sat) => Ok(Some(sat)),
        Err(ThermoError::AboveCriticalPoint) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Quantities that differ between cycles; the rest of `CycleResult` follows from them.
struct Totals {
    q_in_w: f64,
    q_out_w: f64,
    w_in_w: f64,
    w_out_w: f64,
    t_cold_k: f64,
    t_hot_k: f64,
}

impl CycleResult {
    fn power_cycle(
        cfg: &CycleConfig,
        t: Totals,
        states: Vec<CycleStatePoint>,
        components: Vec<ComponentBalance>,
        legs: Vec<ProcessLeg>,
        (dome_liquid, dome_vapor): (Vec<FluidState>, Vec<FluidState>),
    ) -> Self {
        let net_power_w = t.w_out_w - t.w_in_w;
        let thermal_efficiency = (net_power_w / t.q_in_w).max(0.0);
        let carnot_efficiency = 1.0 - t.t_cold_k / t.t_hot_k;
        CycleResult {
            config: cfg.clone(),
            total_exergy_destruction_w: components.iter().map(|c| c.exergy_destruction_w).sum(),
            states,
            components,
            legs,
            dome_liquid,
            dome_vapor,
            net_power_w,
            q_in_w: t.q_in_w,
            q_out_w: t.q_out_w,
            thermal_efficiency,
            carnot_efficiency,
            second_law_efficiency: thermal_efficiency / carnot_efficiency,
            cop_cooling: None,
            cop_heating: None,
            back_work_ratio: t.w_in_w / t.w_out_w,
            propulsion: None,
            warnings_ko: Vec::new(),
            warnings_en: Vec::new(),
            summary_ko: String::new(),
            summary_en: String::new(),
        }
    }
}

fn solve_rankine(cfg: &CycleConfig, ctx: &mut Solver) -> Result<CycleResult, ThermoError> {
    let f = cfg.fluid;
    let spec = f.spec();
    let m = ctx.mass_flow(cfg);
    let (eta_p, eta_t) = ctx.efficiencies(cfg);
    let p_min = saturation_pressure(f, spec.t_min_k + 5.0)?;
    let p_low = ctx.limit(
        ("복수기 압력", "Condenser pressure"),
        Unit::Pressure,
        cfg.p_low_pa,
        p_min,
        spec.p_crit_pa * 0.6,
    );
    let p_high = ctx.limit(
        ("보일러 압력", "Boiler pressure"),
        Unit::Pressure,
        cfg.p_high_pa,
        p_low * 2.5,
        f64::MAX,
    );

    // State 1: Condenser outlet (saturated or slightly subcooled liquid)
    let sat_low = saturation_at_p(f, p_low)?;
    let s1 = if cfg.subcooling_k > 0.05 {
        let t1 = (sat_low.t_sat_k - cfg.subcooling_k).max(spec.t_min_k);
        state_pt(f, p_low, t1)?
    } else {
        sat_low.liquid
    };
    // State 2: Feedwater pump outlet
    let s2 = compress(&s1, p_high, eta_p)?;
    // State 3: Boiler / Superheater outlet
    let t3_min = match saturation_if_subcritical(f, p_high)? {
        Some(sat) => sat.t_sat_k + 5.0,
        None => spec.t_crit_k + 15.0,
    };
    let t3 = ctx.limit(
        ("터빈 입구 온도", "Turbine inlet temperature"),
        Unit::Temperature,
        cfg.t_high_k,
        t3_min,
        f64::MAX,
    );
    let s3 = state_pt(f, p_high, t3)?;

    let mut states = vec![
        point(
            1,
            "1: 복수기 출구 (급수펌프 입구)",
            "1: Condenser Outlet",
            &s1,
        ),
        point(
            2,
            "2: 급수펌프 출구 (보일러 입구)",
            "2: Feedwater Pump Outlet",
            &s2,
        ),
        point(
            3,
            "3: 보일러/과열기 출구 (고압터빈 입구)",
            "3: Boiler / Superheater Outlet",
            &s3,
        ),
    ];
    let mut legs = vec![
        leg(
            "1→2 Pump",
            ctx.polytropic(&s1, &s2, 10),
            ctx.isentrope(&s1, p_high, 10),
        ),
        leg(
            "2→3 Boiler",
            ctx.isobar(f, (p_high, s2.h_j_kg), (p_high, s3.h_j_kg), 28),
            Vec::new(),
        ),
    ];

    // Turbine train: specific work, heat input, entropy generated in it, entropy gain in the boiler.
    let (w_turb, q_boiler, ds_turb, ds_boiler, s_exit) = if cfg.enable_reheat {
        // The optimum reheat pressure is about a quarter of the boiler pressure (Çengel & Boles,
        // Sec. 10-5). √(P_high·P_low) — 0.3 MPa for a 10 MPa boiler — lowers the efficiency instead.
        let p_mid = (0.25 * p_high).max((p_high * p_low).sqrt());
        let s4 = expand(&s3, p_mid, eta_t)?;
        let s5 = state_pt(f, p_mid, t3)?;
        let s6 = expand(&s5, p_low, eta_t)?;
        legs.push(leg(
            "3→4 HP Turbine",
            ctx.polytropic(&s3, &s4, 16),
            ctx.isentrope(&s3, p_mid, 12),
        ));
        legs.push(leg(
            "4→5 Reheater",
            ctx.isobar(f, (p_mid, s4.h_j_kg), (p_mid, s5.h_j_kg), 18),
            Vec::new(),
        ));
        legs.push(leg(
            "5→6 LP Turbine",
            ctx.polytropic(&s5, &s6, 18),
            ctx.isentrope(&s5, p_low, 12),
        ));
        states.push(point(
            4,
            "4: 고압터빈 출구 (재열기 입구)",
            "4: HP Turbine Outlet",
            &s4,
        ));
        states.push(point(
            5,
            "5: 재열기 출구 (저압터빈 입구)",
            "5: Reheater Outlet",
            &s5,
        ));
        states.push(point(
            6,
            "6: 저압터빈 출구 (복수기 입구)",
            "6: LP Turbine Outlet",
            &s6,
        ));
        (
            (s3.h_j_kg - s4.h_j_kg) + (s5.h_j_kg - s6.h_j_kg),
            (s3.h_j_kg - s2.h_j_kg) + (s5.h_j_kg - s4.h_j_kg),
            (s4.s_j_kg_k - s3.s_j_kg_k) + (s6.s_j_kg_k - s5.s_j_kg_k),
            (s3.s_j_kg_k - s2.s_j_kg_k) + (s5.s_j_kg_k - s4.s_j_kg_k),
            s6,
        )
    } else {
        let s4 = expand(&s3, p_low, eta_t)?;
        legs.push(leg(
            "3→4 Turbine",
            ctx.polytropic(&s3, &s4, 22),
            ctx.isentrope(&s3, p_low, 16),
        ));
        states.push(point(
            4,
            "4: 증기터빈 출구 (복수기 입구)",
            "4: Turbine Outlet",
            &s4,
        ));
        (
            s3.h_j_kg - s4.h_j_kg,
            s3.h_j_kg - s2.h_j_kg,
            s4.s_j_kg_k - s3.s_j_kg_k,
            s3.s_j_kg_k - s2.s_j_kg_k,
            s4,
        )
    };
    legs.push(leg(
        if cfg.enable_reheat {
            "6→1 Condenser"
        } else {
            "4→1 Condenser"
        },
        ctx.isobar(f, (p_low, s_exit.h_j_kg), (p_low, s1.h_j_kg), 20),
        Vec::new(),
    ));

    let w_pump = s2.h_j_kg - s1.h_j_kg;
    let q_cond = s_exit.h_j_kg - s1.h_j_kg;
    let t_src = ctx.source(cfg, t3);
    let t_snk = ctx.sink(cfg, s1.t_k);
    let t0 = T0_DEAD_K;
    let (boiler_ko, boiler_en, turb_ko, turb_en) = if cfg.enable_reheat {
        (
            "보일러 & 재열기 (Boiler + Reheater)",
            "Boiler & Reheater",
            "고압 + 저압 증기터빈 (HP+LP Turbine)",
            "HP + LP Steam Turbines",
        )
    } else {
        (
            "보일러 (Boiler)",
            "Steam Boiler",
            "증기 터빈 (Turbine)",
            "Steam Turbine",
        )
    };
    let components = vec![
        balance(
            "급수 펌프 (Pump)",
            "Feedwater Pump",
            0.0,
            -m * w_pump,
            t0,
            m * (s2.s_j_kg_k - s1.s_j_kg_k),
        ),
        balance(
            boiler_ko,
            boiler_en,
            m * q_boiler,
            0.0,
            t0,
            m * (ds_boiler - q_boiler / t_src),
        ),
        balance(turb_ko, turb_en, 0.0, m * w_turb, t0, m * ds_turb),
        balance(
            "복수기 (Condenser)",
            "Condenser",
            -m * q_cond,
            0.0,
            t0,
            m * (s1.s_j_kg_k - s_exit.s_j_kg_k + q_cond / t_snk),
        ),
    ];
    let totals = Totals {
        q_in_w: m * q_boiler,
        q_out_w: m * q_cond,
        w_in_w: m * w_pump,
        w_out_w: m * w_turb,
        t_cold_k: s1.t_k,
        t_hot_k: t3,
    };
    let dome = ctx.dome(f, 70);
    let mut res = CycleResult::power_cycle(cfg, totals, states, components, legs, dome);

    let x_out = s_exit.quality.unwrap_or(1.0);
    let moisture_note_ko = if x_out < 0.88 {
        format!("주의: 터빈 출구 건도가 {:.1}%로 낮아 블레이드 침식 위험이 있습니다 (재열기 활성화 또는 과열 온도 상승 권장).", x_out * 100.0)
    } else {
        format!(
            "터빈 출구 건도 {:.1}%로 블레이드 수분 침식 안전 기준(88% 이상)을 만족합니다.",
            x_out * 100.0
        )
    };
    res.summary_ko = format!(
        "순 출력 {:.2} MW | 열효율 {:.2}% (카르노 한계 {:.1}% 대비 제2법칙 효율 {:.1}%) | {}",
        res.net_power_w * 1e-6,
        res.thermal_efficiency * 100.0,
        res.carnot_efficiency * 100.0,
        res.second_law_efficiency * 100.0,
        moisture_note_ko
    );
    res.summary_en = format!(
        "Net Power {:.2} MW | Thermal Eff {:.2}% (2nd-Law {:.1}% of Carnot {:.1}%) | Turbine Exit Quality {:.1}%",
        res.net_power_w * 1e-6,
        res.thermal_efficiency * 100.0,
        res.second_law_efficiency * 100.0,
        res.carnot_efficiency * 100.0,
        x_out * 100.0
    );
    Ok(res)
}

fn solve_brayton(cfg: &CycleConfig, ctx: &mut Solver) -> Result<CycleResult, ThermoError> {
    let f = cfg.fluid;
    let m = ctx.mass_flow(cfg);
    let (eta_c, eta_t) = ctx.efficiencies(cfg);
    let eps = ctx.effectiveness(cfg);
    let p1 = ctx.limit(
        ("압축기 입구 압력", "Compressor inlet pressure"),
        Unit::Pressure,
        cfg.p_low_pa,
        20_000.0,
        f64::MAX,
    );
    let p2 = ctx.limit(
        ("압축기 출구 압력", "Compressor outlet pressure"),
        Unit::Pressure,
        cfg.p_high_pa,
        p1 * 1.5,
        f64::MAX,
    );
    let t1 = ctx.limit(
        ("압축기 입구 온도", "Compressor inlet temperature"),
        Unit::Temperature,
        cfg.t_low_k,
        f.spec().t_min_k.max(200.0),
        f64::MAX,
    );

    let s1 = state_pt(f, p1, t1)?;
    ctx.expect_gas(&s1);
    let s2 = compress(&s1, p2, eta_c)?;
    let t3 = ctx.limit(
        ("터빈 입구 온도", "Turbine inlet temperature"),
        Unit::Temperature,
        cfg.t_high_k,
        s2.t_k + 20.0,
        f64::MAX,
    );
    let s3 = state_pt(f, p2, t3)?;
    let s4 = expand(&s3, p1, eta_t)?;

    // Optional recuperator (states 2r & 4r) when T4 > T2 and eps > 0
    let q_regen = if eps > 0.01 && s4.t_k > s2.t_k + 1.0 {
        eps * counterflow_heat_limit(&s4, &s2, 0.0)?
    } else {
        0.0
    };
    let recuperated = q_regen > 0.0;
    let (s2r, s4r) = if recuperated {
        (
            state_ph(f, p2, s2.h_j_kg + q_regen)?,
            state_ph(f, p1, s4.h_j_kg - q_regen)?,
        )
    } else {
        (s2.clone(), s4.clone())
    };

    let mut states = vec![
        point(1, "1: 압축기 입구", "1: Compressor Inlet", &s1),
        point(2, "2: 압축기 출구", "2: Compressor Outlet", &s2),
    ];
    if recuperated {
        states.push(point(
            3,
            "2r: 재생기 고압 출구",
            "2r: Recuperator Cold Outlet",
            &s2r,
        ));
    }
    let i3 = states.len() + 1;
    states.push(point(
        i3,
        "3: 연소기 출구 (터빈 입구)",
        "3: Turbine Inlet (TIT)",
        &s3,
    ));
    states.push(point(i3 + 1, "4: 가스터빈 출구", "4: Turbine Outlet", &s4));
    if recuperated {
        states.push(point(
            i3 + 2,
            "4r: 재생기 배기 출구",
            "4r: Recuperator Exhaust",
            &s4r,
        ));
    }

    let mut legs = vec![leg(
        "1→2 Compressor",
        ctx.polytropic(&s1, &s2, 18),
        ctx.isentrope(&s1, p2, 12),
    )];
    if recuperated {
        legs.push(leg(
            "2→2r Recuperator",
            ctx.isobar(f, (p2, s2.h_j_kg), (p2, s2r.h_j_kg), 12),
            Vec::new(),
        ));
    }
    legs.push(leg(
        if recuperated {
            "2r→3 Combustor"
        } else {
            "2→3 Combustor"
        },
        ctx.isobar(f, (p2, s2r.h_j_kg), (p2, s3.h_j_kg), 18),
        Vec::new(),
    ));
    legs.push(leg(
        "3→4 Turbine",
        ctx.polytropic(&s3, &s4, 18),
        ctx.isentrope(&s3, p1, 12),
    ));
    legs.push(leg(
        if recuperated {
            "4→4r→1 Exhaust"
        } else {
            "4→1 Exhaust Heat Rejection"
        },
        ctx.isobar(f, (p1, s4.h_j_kg), (p1, s1.h_j_kg), 20),
        Vec::new(),
    ));

    let q_in = m * (s3.h_j_kg - s2r.h_j_kg);
    let q_out = m * (s4r.h_j_kg - s1.h_j_kg);
    let w_comp = m * (s2.h_j_kg - s1.h_j_kg);
    let w_turb = m * (s3.h_j_kg - s4.h_j_kg);
    let t_src = ctx.source(cfg, t3);
    let t_snk = ctx.sink(cfg, t1);
    let t0 = T0_DEAD_K;
    let mut components = vec![balance(
        "축류 압축기 (Compressor)",
        "Compressor",
        0.0,
        -w_comp,
        t0,
        m * (s2.s_j_kg_k - s1.s_j_kg_k),
    )];
    if recuperated {
        components.push(balance(
            "재생 열교환기 (Recuperator)",
            "Recuperator",
            0.0,
            0.0,
            t0,
            m * ((s2r.s_j_kg_k - s2.s_j_kg_k) + (s4r.s_j_kg_k - s4.s_j_kg_k)),
        ));
    }
    components.push(balance(
        "연소기 / 고온가열기 (Combustor)",
        "Combustor",
        q_in,
        0.0,
        t0,
        m * (s3.s_j_kg_k - s2r.s_j_kg_k) - q_in / t_src,
    ));
    components.push(balance(
        "가스터빈 (Gas Turbine)",
        "Gas Turbine",
        0.0,
        w_turb,
        t0,
        m * (s4.s_j_kg_k - s3.s_j_kg_k),
    ));
    components.push(balance(
        "배기 방열 (Exhaust Rejection)",
        "Exhaust Heat Rejection",
        -q_out,
        0.0,
        t0,
        m * (s1.s_j_kg_k - s4r.s_j_kg_k) + q_out / t_snk,
    ));

    let totals = Totals {
        q_in_w: q_in,
        q_out_w: q_out,
        w_in_w: w_comp,
        w_out_w: w_turb,
        t_cold_k: t1,
        t_hot_k: t3,
    };
    let no_dome = (Vec::new(), Vec::new());
    let mut res = CycleResult::power_cycle(cfg, totals, states, components, legs, no_dome);
    res.summary_ko = format!(
        "압축비 {:.1}:1 | 순 출력 {:.2} MW | 열효율 {:.2}% | 배압비(BWR) {:.1}% (터빈 출력 중 압축기 소모 비율)",
        p2 / p1,
        res.net_power_w * 1e-6,
        res.thermal_efficiency * 100.0,
        res.back_work_ratio * 100.0
    );
    res.summary_en = format!(
        "Pressure Ratio {:.1}:1 | Net Power {:.2} MW | Thermal Eff {:.2}% | Back-Work Ratio {:.1}%",
        p2 / p1,
        res.net_power_w * 1e-6,
        res.thermal_efficiency * 100.0,
        res.back_work_ratio * 100.0
    );
    Ok(res)
}

fn solve_vcc(cfg: &CycleConfig, ctx: &mut Solver) -> Result<CycleResult, ThermoError> {
    let f = cfg.fluid;
    let spec = f.spec();
    let m = ctx.mass_flow(cfg);
    let (eta_c, _) = ctx.efficiencies(cfg);
    let p_min = saturation_pressure(f, spec.t_min_k + 5.0)?;
    let p_evap = ctx.limit(
        ("증발 압력", "Evaporating pressure"),
        Unit::Pressure,
        cfg.p_low_pa,
        p_min,
        spec.p_crit_pa * 0.85,
    );
    let p_cond = ctx.limit(
        ("응축 압력", "Condensing pressure"),
        Unit::Pressure,
        cfg.p_high_pa,
        p_evap * 1.4,
        f64::MAX,
    );

    // State 1: Evaporator outlet (saturated vapor + superheat)
    let sat_evap = saturation_at_p(f, p_evap)?;
    let s1 = if cfg.superheat_k > 0.1 {
        state_pt(f, p_evap, sat_evap.t_sat_k + cfg.superheat_k)?
    } else {
        sat_evap.vapor
    };
    // State 2: Compressor discharge
    let s2 = compress(&s1, p_cond, eta_c)?;
    // State 3: Condenser (subcritical) OR Gas Cooler (transcritical CO2) outlet
    let s3 = match saturation_if_subcritical(f, p_cond)? {
        Some(sat) if cfg.subcooling_k > 0.1 => {
            let t3 = (sat.t_sat_k - cfg.subcooling_k).max(spec.t_min_k);
            state_pt(f, p_cond, t3)?
        }
        Some(sat) => sat.liquid,
        None => {
            let t3 = ctx.limit(
                ("가스쿨러 출구 온도", "Gas-cooler outlet temperature"),
                Unit::Temperature,
                cfg.t_high_k,
                sat_evap.t_sat_k + 5.0,
                s2.t_k - 1.0,
            );
            state_pt(f, p_cond, t3)?
        }
    };
    // State 4: Isenthalpic expansion valve outlet (h4 = h3 at p_evap)
    let s4 = state_ph(f, p_evap, s3.h_j_kg)?;

    let q_evap = m * (s1.h_j_kg - s4.h_j_kg);
    let w_comp = m * (s2.h_j_kg - s1.h_j_kg);
    let q_cond = m * (s2.h_j_kg - s3.h_j_kg);
    if q_evap <= 0.0 {
        ctx.warn(
            "증발기 냉방 능력이 0 이하입니다 (응축기 출구 엔탈피가 너무 높음)".into(),
            "No cooling effect (condenser outlet enthalpy is too high)".into(),
        );
    }
    let cop_c = q_evap / w_comp;
    let cop_h = q_cond / w_comp;

    // The refrigerated space must be warmer than the evaporating refrigerant, the heat sink colder
    // than the refrigerant leaving the condenser.
    let t_cold_res = ctx.source(cfg, s1.t_k);
    let t_hot_res = ctx.sink(cfg, s3.t_k);
    let cop_carnot = t_cold_res / (t_hot_res - t_cold_res).max(1.0);
    let t0 = T0_DEAD_K;

    let components = vec![
        balance(
            "압축기 (Compressor)",
            "Compressor",
            0.0,
            -w_comp,
            t0,
            m * (s2.s_j_kg_k - s1.s_j_kg_k),
        ),
        balance(
            "응축기 / 가스쿨러 (Condenser)",
            "Condenser / Gas Cooler",
            -q_cond,
            0.0,
            t0,
            m * (s3.s_j_kg_k - s2.s_j_kg_k) + q_cond / t_hot_res,
        ),
        balance(
            "팽창밸브 (Throttle Valve)",
            "Expansion Valve",
            0.0,
            0.0,
            t0,
            m * (s4.s_j_kg_k - s3.s_j_kg_k),
        ),
        balance(
            "증발기 (Evaporator)",
            "Evaporator",
            q_evap,
            0.0,
            t0,
            m * (s1.s_j_kg_k - s4.s_j_kg_k) - q_evap / t_cold_res,
        ),
    ];
    let states = vec![
        point(1, "1: 증발기 출구 (과열증기)", "1: Evaporator Outlet", &s1),
        point(2, "2: 압축기 토출구", "2: Compressor Discharge", &s2),
        point(3, "3: 응축기 출구 (과냉액)", "3: Condenser Outlet", &s3),
        point(
            4,
            "4: 팽창밸브 출구 (습증기)",
            "4: Expansion Valve Outlet",
            &s4,
        ),
    ];
    let legs = vec![
        leg(
            "1→2 Compressor",
            ctx.polytropic(&s1, &s2, 16),
            ctx.isentrope(&s1, p_cond, 12),
        ),
        leg(
            "2→3 Condenser",
            ctx.isobar(f, (p_cond, s2.h_j_kg), (p_cond, s3.h_j_kg), 24),
            Vec::new(),
        ),
        leg(
            "3→4 Expansion Valve",
            ctx.isobar(f, (p_cond, s3.h_j_kg), (p_evap, s4.h_j_kg), 14),
            Vec::new(),
        ),
        leg(
            "4→1 Evaporator",
            ctx.isobar(f, (p_evap, s4.h_j_kg), (p_evap, s1.h_j_kg), 20),
            Vec::new(),
        ),
    ];

    let (dome_liquid, dome_vapor) = ctx.dome(f, 70);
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
        total_exergy_destruction_w: components.iter().map(|c| c.exergy_destruction_w).sum(),
        components,
        legs,
        dome_liquid,
        dome_vapor,
        net_power_w: -w_comp,
        q_in_w: q_evap,
        q_out_w: q_cond,
        thermal_efficiency: cop_c,
        carnot_efficiency: cop_carnot,
        second_law_efficiency: (cop_c / cop_carnot).clamp(0.0, 1.0),
        cop_cooling: Some(cop_c),
        cop_heating: Some(cop_h),
        back_work_ratio: 1.0,
        propulsion: None,
        warnings_ko: Vec::new(),
        warnings_en: Vec::new(),
        summary_ko,
        summary_en,
    })
}

/// Common part of the reciprocating-engine cycles: charge state at BDC and real-gas compression.
struct EngineCharge {
    m: f64,
    eta_t: f64,
    rv: f64,
    s1: FluidState,
    s2: FluidState,
}

fn engine_charge(
    cfg: &CycleConfig,
    ctx: &mut Solver,
    rv_range: (f64, f64),
) -> Result<EngineCharge, ThermoError> {
    let f = cfg.fluid;
    let m = ctx.mass_flow(cfg);
    let (eta_c, eta_t) = ctx.efficiencies(cfg);
    let rv = ctx.limit(
        ("압축비", "Compression ratio"),
        Unit::Plain,
        cfg.compression_ratio,
        rv_range.0,
        rv_range.1,
    );
    let p1 = ctx.limit(
        ("흡기 압력", "Intake pressure"),
        Unit::Pressure,
        cfg.p_low_pa,
        30_000.0,
        f64::MAX,
    );
    let t1 = ctx.limit(
        ("흡기 온도", "Intake temperature"),
        Unit::Temperature,
        cfg.t_low_k,
        f.spec().t_min_k.max(220.0),
        f64::MAX,
    );
    let s1 = state_pt(f, p1, t1)?;
    ctx.expect_gas(&s1);
    // The piston does boundary work `w = Δu` on the charge, so the isentropic efficiency applies to
    // internal energy; applying it to temperature is only exact for constant cv.
    let v2 = s1.v_m3_kg / rv;
    let s2s = state_vs(f, v2, s1.s_j_kg_k)?;
    let s2 = state_vu(f, v2, s1.u_j_kg + (s2s.u_j_kg - s1.u_j_kg) / eta_c)?;
    Ok(EngineCharge {
        m,
        eta_t,
        rv,
        s1,
        s2,
    })
}

/// Power stroke of a closed charge from `a` to volume `v` with isentropic efficiency `eta`.
fn expand_closed(a: &FluidState, v: f64, eta: f64) -> Result<FluidState, ThermoError> {
    let ideal = state_vs(a.fluid, v, a.s_j_kg_k)?;
    state_vu(a.fluid, v, a.u_j_kg - eta * (a.u_j_kg - ideal.u_j_kg))
}

fn solve_otto(cfg: &CycleConfig, ctx: &mut Solver) -> Result<CycleResult, ThermoError> {
    let f = cfg.fluid;
    let EngineCharge {
        m,
        eta_t,
        rv,
        s1,
        s2,
    } = engine_charge(cfg, ctx, (2.0, 22.0))?;

    // 2 -> 3 Constant-volume combustion to T3
    let t3 = ctx.limit(
        ("최고 연소 온도", "Peak temperature"),
        Unit::Temperature,
        cfg.t_high_k,
        s2.t_k + 20.0,
        f64::MAX,
    );
    let s3 = state_tv(f, t3, s2.v_m3_kg)?;
    // 3 -> 4 Power stroke back to v1
    let s4 = expand_closed(&s3, s1.v_m3_kg, eta_t)?;

    let q_in = m * (s3.u_j_kg - s2.u_j_kg);
    let q_out = m * (s4.u_j_kg - s1.u_j_kg);
    let w_comp = m * (s2.u_j_kg - s1.u_j_kg);
    let w_exp = m * (s3.u_j_kg - s4.u_j_kg);
    let t_src = ctx.source(cfg, t3);
    let t_snk = ctx.sink(cfg, s1.t_k);
    let t0 = T0_DEAD_K;
    let components = vec![
        balance(
            "압축 행정 (1→2 Compression)",
            "Compression Stroke",
            0.0,
            -w_comp,
            t0,
            m * (s2.s_j_kg_k - s1.s_j_kg_k),
        ),
        balance(
            "정적 연소 (2→3 Isochoric Combustion)",
            "Isochoric Combustion",
            q_in,
            0.0,
            t0,
            m * (s3.s_j_kg_k - s2.s_j_kg_k) - q_in / t_src,
        ),
        balance(
            "팽창 동력 행정 (3→4 Expansion)",
            "Power Stroke",
            0.0,
            w_exp,
            t0,
            m * (s4.s_j_kg_k - s3.s_j_kg_k),
        ),
        balance(
            "배기 방열 (4→1 Blowdown)",
            "Exhaust Blowdown",
            -q_out,
            0.0,
            t0,
            m * (s1.s_j_kg_k - s4.s_j_kg_k) + q_out / t_snk,
        ),
    ];
    let states = vec![
        point(1, "1: 하사점 흡기 완료 (BDC)", "1: Intake BDC", &s1),
        point(2, "2: 상사점 압축 완료 (TDC)", "2: Compression TDC", &s2),
        point(3, "3: 점화 최고온도 (Peak)", "3: Peak Combustion", &s3),
        point(4, "4: 팽창 말기 (Exhaust BDC)", "4: Expansion BDC", &s4),
    ];
    let legs = vec![
        leg("1→2 Compression", ctx.polytropic(&s1, &s2, 16), Vec::new()),
        leg("2→3 Combustion", ctx.isochor(&s2, &s3, 16), Vec::new()),
        leg("3→4 Power Stroke", ctx.polytropic(&s3, &s4, 16), Vec::new()),
        leg("4→1 Exhaust", ctx.isochor(&s4, &s1, 16), Vec::new()),
    ];
    let totals = Totals {
        q_in_w: q_in,
        q_out_w: q_out,
        w_in_w: w_comp,
        w_out_w: w_exp,
        t_cold_k: s1.t_k,
        t_hot_k: t3,
    };
    let no_dome = (Vec::new(), Vec::new());
    let mut res = CycleResult::power_cycle(cfg, totals, states, components, legs, no_dome);
    let mep_kpa = res.net_power_w / m / (s1.v_m3_kg - s2.v_m3_kg) * 1e-3;
    res.summary_ko = format!(
        "압축비 {:.1}:1 | 제동 출력 {:.1} kW | 열효율 {:.1}% | 평균유효압력(MEP) {:.0} kPa | 최고압력 {:.2} MPa",
        rv, res.net_power_w * 1e-3, res.thermal_efficiency * 100.0, mep_kpa, s3.p_pa * 1e-6
    );
    res.summary_en = format!(
        "CR {:.1}:1 | Power {:.1} kW | Thermal Eff {:.1}% | MEP {:.0} kPa | Pmax {:.2} MPa",
        rv,
        res.net_power_w * 1e-3,
        res.thermal_efficiency * 100.0,
        mep_kpa,
        s3.p_pa * 1e-6
    );
    Ok(res)
}

/// Heats a gas along the isobar of `a` until its specific volume is `v` (`v ∝ T` to first order).
fn isobaric_state_at_volume(a: &FluidState, v: f64) -> Result<FluidState, ThermoError> {
    let mut st = a.clone();
    for _ in 0..60 {
        let ratio = v / st.v_m3_kg;
        if (ratio - 1.0).abs() < 1e-11 {
            break;
        }
        st = state_pt(a.fluid, a.p_pa, st.t_k * ratio)?;
    }
    Ok(st)
}

fn solve_diesel(cfg: &CycleConfig, ctx: &mut Solver) -> Result<CycleResult, ThermoError> {
    let EngineCharge {
        m,
        eta_t,
        rv,
        s1,
        s2,
    } = engine_charge(cfg, ctx, (8.0, 26.0))?;
    let f = cfg.fluid;

    // 2 -> 3 Isobaric injection up to the cutoff volume v3 = rc·v2, ended early when the charge
    // reaches the peak-temperature limit t_high_k.
    let rc = ctx.limit(
        ("단절비", "Cutoff ratio"),
        Unit::Plain,
        cfg.cutoff_ratio,
        1.05,
        0.6 * rv,
    );
    let t_limit = ctx.limit(
        ("최고 연소 온도", "Peak temperature"),
        Unit::Temperature,
        cfg.t_high_k,
        s2.t_k + 20.0,
        f.spec().t_max_k,
    );
    let at_limit = state_pt(f, s2.p_pa, t_limit)?;
    let s3 = if at_limit.v_m3_kg <= rc * s2.v_m3_kg {
        // A regular operating limit rather than an unusable input, hence no `limit`.
        let reached = at_limit.v_m3_kg / s2.v_m3_kg;
        ctx.warn(
            format!("최고 연소 온도 제한으로 단절비 {rc:.2} → {reached:.2}"),
            format!("Cutoff ratio {rc:.2} → {reached:.2} (peak-temperature limit)"),
        );
        at_limit
    } else {
        isobaric_state_at_volume(&s2, rc * s2.v_m3_kg)?
    };
    // 3 -> 4 Expansion to v1
    let s4 = expand_closed(&s3, s1.v_m3_kg, eta_t)?;

    // Diesel 2->3 is constant pressure (q_in = h3 - h2), 4->1 is constant volume (q_out = u4 - u1)
    let q_in = m * (s3.h_j_kg - s2.h_j_kg);
    let q_out = m * (s4.u_j_kg - s1.u_j_kg);
    let w_comp = m * (s2.u_j_kg - s1.u_j_kg);
    let w_injection = m * s2.p_pa * (s3.v_m3_kg - s2.v_m3_kg);
    let w_stroke = m * (s3.u_j_kg - s4.u_j_kg);
    let t_src = ctx.source(cfg, s3.t_k);
    let t_snk = ctx.sink(cfg, s1.t_k);
    let t0 = T0_DEAD_K;
    let components = vec![
        balance(
            "고압축 행정 (1→2 Compression)",
            "Compression Stroke",
            0.0,
            -w_comp,
            t0,
            m * (s2.s_j_kg_k - s1.s_j_kg_k),
        ),
        balance(
            "정압 분사 연소 (2→3 Isobaric Injection)",
            "Isobaric Combustion",
            q_in,
            w_injection,
            t0,
            m * (s3.s_j_kg_k - s2.s_j_kg_k) - q_in / t_src,
        ),
        balance(
            "팽창 행정 (3→4 Expansion)",
            "Expansion Stroke",
            0.0,
            w_stroke,
            t0,
            m * (s4.s_j_kg_k - s3.s_j_kg_k),
        ),
        balance(
            "배기 방열 (4→1 Exhaust)",
            "Exhaust Blowdown",
            -q_out,
            0.0,
            t0,
            m * (s1.s_j_kg_k - s4.s_j_kg_k) + q_out / t_snk,
        ),
    ];
    let states = vec![
        point(1, "1: 흡기 하사점 (BDC)", "1: Intake BDC", &s1),
        point(2, "2: 압축 상사점 (TDC)", "2: Compression TDC", &s2),
        point(3, "3: 연료분사 종료점 (Cutoff)", "3: Cutoff Point", &s3),
        point(4, "4: 팽창 하사점 (Exhaust BDC)", "4: Expansion BDC", &s4),
    ];
    let legs = vec![
        leg("1→2 Compression", ctx.polytropic(&s1, &s2, 16), Vec::new()),
        leg(
            "2→3 Isobaric Injection",
            ctx.isobar(f, (s2.p_pa, s2.h_j_kg), (s3.p_pa, s3.h_j_kg), 16),
            Vec::new(),
        ),
        leg("3→4 Expansion", ctx.polytropic(&s3, &s4, 16), Vec::new()),
        leg("4→1 Exhaust", ctx.isochor(&s4, &s1, 16), Vec::new()),
    ];
    let totals = Totals {
        q_in_w: q_in,
        q_out_w: q_out,
        w_in_w: w_comp,
        w_out_w: w_injection + w_stroke,
        t_cold_k: s1.t_k,
        t_hot_k: s3.t_k,
    };
    let no_dome = (Vec::new(), Vec::new());
    let mut res = CycleResult::power_cycle(cfg, totals, states, components, legs, no_dome);
    let mep_kpa = res.net_power_w / m / (s1.v_m3_kg - s2.v_m3_kg) * 1e-3;
    let rc = s3.v_m3_kg / s2.v_m3_kg;
    res.summary_ko = format!(
        "압축비 {:.1}:1 (단절비 {:.2}) | 출력 {:.1} kW | 열효율 {:.1}% | MEP {:.0} kPa",
        rv,
        rc,
        res.net_power_w * 1e-3,
        res.thermal_efficiency * 100.0,
        mep_kpa
    );
    res.summary_en = format!(
        "CR {:.1}:1 (Cutoff {:.2}) | Power {:.1} kW | Thermal Eff {:.1}% | MEP {:.0} kPa",
        rv,
        rc,
        res.net_power_w * 1e-3,
        res.thermal_efficiency * 100.0,
        mep_kpa
    );
    Ok(res)
}

fn solve_stirling(cfg: &CycleConfig, ctx: &mut Solver) -> Result<CycleResult, ThermoError> {
    let f = cfg.fluid;
    let m = ctx.mass_flow(cfg);
    let (eta_c, eta_t) = ctx.efficiencies(cfg);
    let eps = ctx.effectiveness(cfg);
    let rv = ctx.limit(
        ("체적비", "Volume ratio"),
        Unit::Plain,
        cfg.compression_ratio,
        1.2,
        20.0,
    );
    let p1 = ctx.limit(
        ("최저 압력", "Minimum pressure"),
        Unit::Pressure,
        cfg.p_low_pa,
        10_000.0,
        f64::MAX,
    );
    let t_low = ctx.limit(
        ("저온부 온도", "Cold-end temperature"),
        Unit::Temperature,
        cfg.t_low_k,
        f.spec().t_min_k.max(150.0),
        f64::MAX,
    );
    let t_high = ctx.limit(
        ("고온부 온도", "Hot-end temperature"),
        Unit::Temperature,
        cfg.t_high_k,
        t_low + 50.0,
        f64::MAX,
    );

    // 1 -> 2 Isothermal compression at T_low from v1 to v2 = v1 / rv
    let s1 = state_pt(f, p1, t_low)?;
    ctx.expect_gas(&s1);
    let (v1, v2) = (s1.v_m3_kg, s1.v_m3_kg / rv);
    let s2 = state_tv(f, t_low, v2)?;
    // 2 -> 3 Isochoric regeneration at v2, 3 -> 4 isothermal expansion, 4 -> 1 regeneration at v1
    let s3 = state_tv(f, t_high, v2)?;
    let s4 = state_tv(f, t_high, v1)?;

    // Reversible isothermal work of the real gas is the change of Helmholtz energy, w = T Δs - Δu.
    let helmholtz = |st: &FluidState| st.u_j_kg - st.t_k * st.s_j_kg_k;
    let w_comp = m * (helmholtz(&s2) - helmholtz(&s1)) / eta_c;
    let w_exp = m * (helmholtz(&s3) - helmholtz(&s4)) * eta_t;
    // 1st law of the two isothermal processes, then of the two regenerator passes.
    let q_cooler = w_comp - m * (s2.u_j_kg - s1.u_j_kg);
    let q_heater = w_exp + m * (s4.u_j_kg - s3.u_j_kg);
    let du_heating = m * (s3.u_j_kg - s2.u_j_kg);
    let du_cooling = m * (s4.u_j_kg - s1.u_j_kg);
    let q_regen = eps * du_heating.min(du_cooling);
    let (q_makeup, q_dump) = (du_heating - q_regen, du_cooling - q_regen);

    let t_src = ctx.source(cfg, t_high);
    let t_snk = ctx.sink(cfg, t_low);
    let t0 = T0_DEAD_K;
    let components = vec![
        balance(
            "저온부 등온압축 (Cooler)",
            "Isothermal Compression",
            -q_cooler,
            -w_comp,
            t0,
            m * (s2.s_j_kg_k - s1.s_j_kg_k) + q_cooler / t_snk,
        ),
        // The part of the matrix heat that is not recovered is made up by the heater and dumped in
        // the cooler.
        balance(
            "재생기 매트릭스 (Regenerator)",
            "Regenerator Matrix",
            q_makeup - q_dump,
            0.0,
            t0,
            m * ((s3.s_j_kg_k - s2.s_j_kg_k) + (s1.s_j_kg_k - s4.s_j_kg_k)) - q_makeup / t_src
                + q_dump / t_snk,
        ),
        balance(
            "고온부 등온팽창 (Heater)",
            "Isothermal Expansion",
            q_heater,
            w_exp,
            t0,
            m * (s4.s_j_kg_k - s3.s_j_kg_k) - q_heater / t_src,
        ),
    ];
    let states = vec![
        point(1, "1: 저온 최대체적", "1: Cold Max Volume", &s1),
        point(2, "2: 저온 압축완료", "2: Cold Compressed", &s2),
        point(3, "3: 고온 재생가열 완료", "3: Hot Regenerated", &s3),
        point(4, "4: 고온 팽창완료", "4: Hot Expanded", &s4),
    ];
    let legs = vec![
        leg(
            "1→2 Isothermal Comp",
            ctx.isotherm(&s1, &s2, 16),
            Vec::new(),
        ),
        leg(
            "2→3 Regenerator Heat",
            ctx.isochor(&s2, &s3, 14),
            Vec::new(),
        ),
        leg("3→4 Isothermal Exp", ctx.isotherm(&s3, &s4, 16), Vec::new()),
        leg(
            "4→1 Regenerator Cool",
            ctx.isochor(&s4, &s1, 14),
            Vec::new(),
        ),
    ];
    let totals = Totals {
        q_in_w: q_heater + q_makeup,
        q_out_w: q_cooler + q_dump,
        w_in_w: w_comp,
        w_out_w: w_exp,
        t_cold_k: t_low,
        t_hot_k: t_high,
    };
    let no_dome = (Vec::new(), Vec::new());
    let mut res = CycleResult::power_cycle(cfg, totals, states, components, legs, no_dome);
    res.summary_ko = format!(
        "재생효율 {:.0}% | 순 출력 {:.2} kW | 열효율 {:.1}% (카르노 한계 {:.1}%)",
        eps * 100.0,
        res.net_power_w * 1e-3,
        res.thermal_efficiency * 100.0,
        res.carnot_efficiency * 100.0
    );
    res.summary_en = format!(
        "Regen {:.0}% | Net Power {:.2} kW | Thermal Eff {:.1}% (Carnot {:.1}%)",
        eps * 100.0,
        res.net_power_w * 1e-3,
        res.thermal_efficiency * 100.0,
        res.carnot_efficiency * 100.0
    );
    Ok(res)
}

/// Combined-Cycle Gas Turbine (CCGT): topping Brayton air cycle, single-pressure HRSG and bottoming
/// steam Rankine cycle. The steam flow is the largest one that keeps the evaporator pinch, the
/// superheater approach and the stack temperature within their limits.
fn solve_combined_cycle(cfg: &CycleConfig, ctx: &mut Solver) -> Result<CycleResult, ThermoError> {
    /// Smallest gas-to-saturated-steam temperature difference in the HRSG [K].
    const PINCH_K: f64 = 10.0;
    /// Gas inlet minus live-steam temperature [K].
    const APPROACH_K: f64 = 35.0;
    /// Acid dew-point limit of the stack [K] (115 °C).
    const T_STACK_MIN: f64 = 388.15;
    const P_STEAM_MAX: f64 = 6.0e6;
    const T_STEAM_MAX: f64 = 833.15;

    // 1. Topping Brayton Gas Turbine (force regenerator=0 so hot exhaust drives HRSG)
    let mut gas_cfg = cfg.clone();
    gas_cfg.kind = CycleKind::Brayton;
    gas_cfg.fluid = FluidKind::Air;
    gas_cfg.regenerator_effectiveness = 0.0;
    let gas = solve_brayton(&gas_cfg, ctx)?;
    let m_gas = ctx.mass_flow(cfg);
    let gas_in = &gas.states[0].state;
    let gas_exh = &gas.states[3].state;
    let p_gas = gas_exh.p_pa;
    let air = |t: f64| state_pt(FluidKind::Air, p_gas, t);

    // 2. Bottoming steam cycle, solved per kg of steam. Live-steam pressure slides down when the
    // exhaust is too cold for the design pressure.
    let t_sat_max = gas_exh.t_k - APPROACH_K - 25.0;
    let mut steam = None;
    let mut m_steam = 0.0;
    let mut gas_stack = gas_exh.clone();
    if t_sat_max > T_STACK_MIN + PINCH_K {
        let p_steam = saturation_pressure(FluidKind::Water, t_sat_max.min(600.0))?.min(P_STEAM_MAX);
        let mut stm_cfg = CycleConfig::preset(CycleKind::Rankine);
        stm_cfg.mass_flow_kg_s = 1.0;
        stm_cfg.p_high_pa = p_steam;
        stm_cfg.p_low_pa = 10_000.0;
        stm_cfg.t_high_k = (gas_exh.t_k - APPROACH_K).min(T_STEAM_MAX);
        stm_cfg.enable_reheat = false;
        stm_cfg.eta_turbine = cfg.eta_turbine;
        stm_cfg.eta_compressor = cfg.eta_compressor;
        stm_cfg.t_sink_k = cfg.t_sink_k;
        let mut unit_ctx = Solver::default();
        let unit = solve_rankine(&stm_cfg, &mut unit_ctx)?;
        ctx.limited += unit_ctx.limited;
        for (ko, en) in unit_ctx.ko.into_iter().zip(unit_ctx.en) {
            ctx.warn(ko, en);
        }
        let (feed, live) = (&unit.states[1].state, &unit.states[2].state);
        let sat = saturation_at_p(FluidKind::Water, p_steam)?;
        let h_pinch = air(sat.t_sat_k + PINCH_K)?.h_j_kg;
        m_steam = m_gas * (gas_exh.h_j_kg - h_pinch) / (live.h_j_kg - sat.liquid.h_j_kg);
        // The economizer cools the gas further, down to the acid dew point at most.
        let h_stack_min = air(T_STACK_MIN)?.h_j_kg;
        let dh_steam = live.h_j_kg - feed.h_j_kg;
        m_steam = m_steam.min(m_gas * (gas_exh.h_j_kg - h_stack_min) / dh_steam);
        let h_stack = gas_exh.h_j_kg - m_steam * dh_steam / m_gas;
        gas_stack = state_ph(FluidKind::Air, p_gas, h_stack)?;
        steam = Some(unit);
    } else {
        ctx.warn(
            format!(
                "가스터빈 배기 온도 {:.0} °C가 낮아 증기 사이클을 가동할 수 없습니다",
                gas_exh.t_k - 273.15
            ),
            format!(
                "Gas-turbine exhaust at {:.0} °C is too cold to raise steam",
                gas_exh.t_k - 273.15
            ),
        );
    }

    let q_stack = m_gas * (gas_stack.h_j_kg - gas_in.h_j_kg);
    let t_snk = ctx.sink(cfg, gas_in.t_k);
    let t0 = T0_DEAD_K;
    let mut components: Vec<ComponentBalance> = gas
        .components
        .iter()
        .filter(|c| !c.name_en.contains("Exhaust"))
        .cloned()
        .collect();
    let mut ds_steam = 0.0;
    let (mut w_steam, mut w_pump, mut q_cond) = (0.0, 0.0, 0.0);
    if let Some(unit) = &steam {
        ds_steam = unit.states[2].state.s_j_kg_k - unit.states[1].state.s_j_kg_k;
        w_steam = m_steam * unit.net_power_w;
        w_pump = -m_steam * unit.components[0].w_dot_w;
        q_cond = m_steam * unit.q_out_w;
    }
    components.push(balance(
        format!("폐열회수보일러 HRSG (증기 {m_steam:.1} kg/s)"),
        format!("HRSG Boiler (Steam {m_steam:.1} kg/s)"),
        0.0,
        0.0,
        t0,
        m_gas * (gas_stack.s_j_kg_k - gas_exh.s_j_kg_k) + m_steam * ds_steam,
    ));
    for c in steam.iter().flat_map(|unit| &unit.components) {
        if !c.name_en.contains("Boiler") {
            components.push(ComponentBalance {
                q_dot_w: m_steam * c.q_dot_w,
                w_dot_w: m_steam * c.w_dot_w,
                exergy_destruction_w: m_steam * c.exergy_destruction_w,
                ..c.clone()
            });
        }
    }
    components.push(balance(
        "연돌 배기 손실 (Stack)",
        "Stack Gas Loss",
        -q_stack,
        0.0,
        t0,
        m_gas * (gas_in.s_j_kg_k - gas_stack.s_j_kg_k) + q_stack / t_snk,
    ));

    let mut states = gas.states.clone();
    states.push(point(
        states.len() + 1,
        "5: HRSG 배기가스 출구 (연돌)",
        "5: HRSG Stack Exhaust",
        &gas_stack,
    ));
    let mut legs = gas.legs.clone();
    legs.push(leg(
        "4→5 HRSG Gas Cooling",
        ctx.isobar(
            FluidKind::Air,
            (p_gas, gas_exh.h_j_kg),
            (p_gas, gas_stack.h_j_kg),
            14,
        ),
        Vec::new(),
    ));

    let gas_comp = -gas.components[0].w_dot_w;
    let totals = Totals {
        q_in_w: gas.q_in_w,
        q_out_w: q_stack + q_cond,
        w_in_w: gas_comp + w_pump,
        w_out_w: gas.net_power_w + gas_comp + w_steam + w_pump,
        t_cold_k: gas_in.t_k,
        t_hot_k: gas.states[2].state.t_k,
    };
    let no_dome = (Vec::new(), Vec::new());
    let mut res = CycleResult::power_cycle(cfg, totals, states, components, legs, no_dome);
    // Kept as the gas-turbine figure: compressor share of the gas-turbine output.
    res.back_work_ratio = gas.back_work_ratio;
    res.summary_ko = format!(
        "CCGT 복합효율 {:.1}% (카르노 {:.1}%) | 총 출력 {:.1} MW (가스터빈 {:.1} + 증기터빈 {:.1} MW, 증기 {:.1} kg/s)",
        res.thermal_efficiency * 100.0,
        res.carnot_efficiency * 100.0,
        res.net_power_w * 1e-6,
        gas.net_power_w * 1e-6,
        w_steam * 1e-6,
        m_steam
    );
    res.summary_en = format!(
        "CCGT Eff {:.1}% (Carnot {:.1}%) | Net {:.1} MW (GT {:.1} + ST {:.1} MW, Steam {:.1} kg/s)",
        res.thermal_efficiency * 100.0,
        res.carnot_efficiency * 100.0,
        res.net_power_w * 1e-6,
        gas.net_power_w * 1e-6,
        w_steam * 1e-6,
        m_steam
    );
    Ok(res)
}

/// Supercritical CO2 (sCO2) Recuperated Brayton Cycle operating near the CO2 critical point.
fn solve_sco2_brayton(cfg: &CycleConfig, ctx: &mut Solver) -> Result<CycleResult, ThermoError> {
    let spec = FluidKind::CO2.spec();
    let mut c = cfg.clone();
    c.fluid = FluidKind::CO2;
    // Keep low side safely above CO2 critical pressure & temperature
    c.p_low_pa = ctx.limit(
        ("압축기 입구 압력", "Compressor inlet pressure"),
        Unit::Pressure,
        cfg.p_low_pa,
        spec.p_crit_pa * 1.005,
        f64::MAX,
    );
    c.t_low_k = ctx.limit(
        ("압축기 입구 온도", "Compressor inlet temperature"),
        Unit::Temperature,
        cfg.t_low_k,
        spec.t_crit_k + 0.5,
        f64::MAX,
    );

    let mut res = solve_brayton(&c, ctx)?;
    res.config = cfg.clone();
    // Attach CO2 saturation dome so user sees supercritical compression right above the critical point!
    (res.dome_liquid, res.dome_vapor) = ctx.dome(FluidKind::CO2, 32);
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
fn solve_organic_rankine(cfg: &CycleConfig, ctx: &mut Solver) -> Result<CycleResult, ThermoError> {
    let mut f = cfg.fluid;
    if matches!(
        f,
        FluidKind::Air | FluidKind::Nitrogen | FluidKind::Hydrogen | FluidKind::Methane
    ) {
        ctx.warn(
            format!(
                "{}는 상온에서 응축되지 않아 R-1234yf로 계산했습니다",
                f.label_ko()
            ),
            format!(
                "{} does not condense at ambient temperature; solved with R-1234yf",
                f.label_en()
            ),
        );
        f = FluidKind::R1234yf;
    }
    let spec = f.spec();
    let m = ctx.mass_flow(cfg);
    let (eta_p, eta_t) = ctx.efficiencies(cfg);
    let eps = ctx.effectiveness(cfg);
    let p_low = ctx.limit(
        ("응축 압력", "Condensing pressure"),
        Unit::Pressure,
        cfg.p_low_pa,
        saturation_pressure(f, spec.t_min_k + 5.0)?,
        spec.p_crit_pa * 0.55,
    );
    let p_high = ctx.limit(
        ("증발 압력", "Evaporating pressure"),
        Unit::Pressure,
        cfg.p_high_pa,
        p_low * 1.4,
        spec.p_crit_pa * 0.95,
    );

    let sat_low = saturation_at_p(f, p_low)?;
    let sat_high = saturation_at_p(f, p_high)?;
    let t1 = (sat_low.t_sat_k - cfg.subcooling_k.max(0.1)).max(spec.t_min_k);
    let s1 = state_pt(f, p_low, t1)?;
    let s2 = compress(&s1, p_high, eta_p)?;
    let t3 = ctx.limit(
        ("팽창기 입구 온도", "Expander inlet temperature"),
        Unit::Temperature,
        cfg.t_high_k,
        sat_high.t_sat_k + cfg.superheat_k.max(1.0),
        f64::MAX,
    );
    let s3 = state_pt(f, p_high, t3)?;
    let s4 = expand(&s3, p_low, eta_t)?;

    // Optional Internal Heat Exchanger (IHX): dry organic vapor at s4 preheats pumped liquid s2 -> s2r
    let dh_ihx = if eps > 0.01 && s4.t_k > s2.t_k + 1.0 {
        eps * counterflow_heat_limit(&s4, &s2, sat_low.t_sat_k)?
    } else {
        0.0
    };
    let (s2r, s4r) = if dh_ihx > 0.0 {
        (
            state_ph(f, p_high, s2.h_j_kg + dh_ihx)?,
            state_ph(f, p_low, s4.h_j_kg - dh_ihx)?,
        )
    } else {
        (s2.clone(), s4.clone())
    };

    let w_pump = m * (s2.h_j_kg - s1.h_j_kg);
    let w_turb = m * (s3.h_j_kg - s4.h_j_kg);
    let q_in = m * (s3.h_j_kg - s2r.h_j_kg);
    let q_out = m * (s4r.h_j_kg - s1.h_j_kg);
    let q_ihx = m * dh_ihx;
    let t_src = ctx.source(cfg, t3);
    let t_snk = ctx.sink(cfg, s1.t_k);
    let t0 = T0_DEAD_K;
    let components = vec![
        balance(
            "유기유체 순환펌프 (ORC Pump)",
            "ORC Pump",
            0.0,
            -w_pump,
            t0,
            m * (s2.s_j_kg_k - s1.s_j_kg_k),
        ),
        balance(
            format!("내부 열교환기 IHX (회수 {:.1} kW)", q_ihx * 1e-3),
            format!("Internal Heat Exchanger ({:.1} kW)", q_ihx * 1e-3),
            0.0,
            0.0,
            t0,
            m * ((s2r.s_j_kg_k - s2.s_j_kg_k) + (s4r.s_j_kg_k - s4.s_j_kg_k)),
        ),
        balance(
            "폐열 증발기 (Evaporator)",
            "Waste-Heat Evaporator",
            q_in,
            0.0,
            t0,
            m * (s3.s_j_kg_k - s2r.s_j_kg_k) - q_in / t_src,
        ),
        balance(
            "유기 팽창기/터빈 (ORC Expander)",
            "ORC Expander",
            0.0,
            w_turb,
            t0,
            m * (s4.s_j_kg_k - s3.s_j_kg_k),
        ),
        balance(
            "응축기 (Condenser)",
            "Condenser",
            -q_out,
            0.0,
            t0,
            m * (s1.s_j_kg_k - s4r.s_j_kg_k) + q_out / t_snk,
        ),
    ];
    let states = vec![
        point(1, "1: 응축기 출구 (펌프 입구)", "1: Condenser Out", &s1),
        point(2, "2: 펌프 출구 (고압 액체)", "2: Pump Out", &s2),
        point(3, "3: 증발기 출구 (팽창기 입구)", "3: Evaporator Out", &s3),
        point(4, "4: 팽창기 출구", "4: Expander Out", &s4),
    ];
    let legs = vec![
        leg(
            "1→2 Pump",
            ctx.polytropic(&s1, &s2, 4),
            ctx.isentrope(&s1, p_high, 4),
        ),
        leg(
            "2→3 IHX + Evaporator",
            ctx.isobar(f, (p_high, s2.h_j_kg), (p_high, s3.h_j_kg), 22),
            Vec::new(),
        ),
        leg(
            "3→4 Expander",
            ctx.polytropic(&s3, &s4, 14),
            ctx.isentrope(&s3, p_low, 10),
        ),
        leg(
            "4→1 IHX + Condenser",
            ctx.isobar(f, (p_low, s4.h_j_kg), (p_low, s1.h_j_kg), 22),
            Vec::new(),
        ),
    ];
    let totals = Totals {
        q_in_w: q_in,
        q_out_w: q_out,
        w_in_w: w_pump,
        w_out_w: w_turb,
        t_cold_k: sat_low.t_sat_k,
        t_hot_k: t3,
    };
    let dome = ctx.dome(f, 36);
    let mut res = CycleResult::power_cycle(cfg, totals, states, components, legs, dome);
    res.summary_ko = format!(
        "ORC ({}) | 폐열원 {:.1}°C · 팽창기 입구 {:.1}°C | 열효율 {:.1}% (카르노 {:.1}%) | 순 출력 {:.1} kW",
        f.label_ko(),
        t_src - 273.15,
        t3 - 273.15,
        res.thermal_efficiency * 100.0,
        res.carnot_efficiency * 100.0,
        res.net_power_w * 1e-3
    );
    res.summary_en = format!(
        "ORC ({}) | Source {:.1}°C, Expander Inlet {:.1}°C | Thermal Eff {:.1}% (Carnot {:.1}%) | Net {:.1} kW",
        f.label_en(),
        t_src - 273.15,
        t3 - 273.15,
        res.thermal_efficiency * 100.0,
        res.carnot_efficiency * 100.0,
        res.net_power_w * 1e-3
    );
    Ok(res)
}

/// Real-gas Aircraft Jet Engine (Turbojet) Propulsion Cycle:
/// `0 (Ambient) -> 1 (Ram Diffuser) -> 2 (Axial Compressor) -> 3 (Combustor / TIT) -> 4 (Work-Matched HPT) -> 5 (Exhaust Nozzle)`.
///
/// The nozzle is assumed to expand fully to ambient pressure; exergy is counted from the freestream.
fn solve_turbojet(cfg: &CycleConfig, ctx: &mut Solver) -> Result<CycleResult, ThermoError> {
    const ETA_D: f64 = 0.92; // Ram diffuser isentropic recovery efficiency
    const ETA_N: f64 = 0.95; // Exhaust nozzle isentropic efficiency
    const LHV_JET_A1: f64 = 43.15e6;
    let f = cfg.fluid;
    let m = ctx.mass_flow(cfg);
    let (eta_c, eta_t) = ctx.efficiencies(cfg);
    let p0 = ctx.limit(
        ("외기 압력", "Ambient pressure"),
        Unit::Pressure,
        cfg.p_low_pa,
        1_000.0,
        200_000.0,
    );
    let t0 = ctx.limit(
        ("외기 온도", "Ambient temperature"),
        Unit::Temperature,
        cfg.t_low_k,
        f.spec().t_min_k.max(180.0),
        340.0,
    );
    let mach = ctx.limit(
        ("비행 마하수", "Flight Mach number"),
        Unit::Plain,
        cfg.flight_mach,
        0.0,
        2.5,
    );

    // State 0: Ambient Freestream
    let s0 = state_pt(f, p0, t0)?;
    ctx.expect_gas(&s0);
    let v0 = mach * s0.sound_speed_m_s;
    let ke0 = 0.5 * v0 * v0;
    // State 1: Ram Diffuser Exit (stagnation enthalpy h1 = h0 + V0^2 / 2). The isentropic diffuser
    // efficiency is the share of the kinetic energy that appears as isentropic pressure rise.
    let p1 = isentropic_pressure(&s0, s0.h_j_kg + ETA_D * ke0)?;
    let s1 = state_ph(f, p1, s0.h_j_kg + ke0)?;
    // State 2: Axial Compressor Exit
    let p2 = ctx.limit(
        ("압축기 출구 압력", "Compressor outlet pressure"),
        Unit::Pressure,
        cfg.p_high_pa,
        p1 * 1.5,
        f64::MAX,
    );
    let s2 = compress(&s1, p2, eta_c)?;
    let w_comp = s2.h_j_kg - s1.h_j_kg;
    // State 3: Annular Combustor Exit / HPT Inlet (4% realistic combustor total pressure drop)
    let p3 = p2 * 0.96;
    let t3 = ctx.limit(
        ("터빈 입구 온도", "Turbine inlet temperature"),
        Unit::Temperature,
        cfg.t_high_k,
        s2.t_k + 50.0,
        f64::MAX,
    );
    let s3 = state_pt(f, p3, t3)?;
    let q_in_spec = s3.h_j_kg - s2.h_j_kg;
    // State 4: HPT Turbine Exit — work-matched to Compressor (`w_turb = w_comp`)
    let p4 = isentropic_pressure(&s3, s3.h_j_kg - w_comp / eta_t).unwrap_or(0.0);
    if p4 <= p0 {
        return Err(ThermoError::ConvergenceFailed(
            "터빈 출력으로 압축기를 구동할 수 없습니다 — 터빈 입구 온도를 높이거나 압축비를 낮추세요 \
             (turbine cannot drive the compressor)"
                .into(),
        ));
    }
    let s4 = state_ph(f, p4, s3.h_j_kg - w_comp)?;
    // State 5: Exhaust Nozzle Exit (expanded to ambient P0)
    let s5 = expand(&s4, p0, ETA_N)?;

    // Jet Propulsion KPIs
    let dh_noz = s4.h_j_kg - s5.h_j_kg;
    let v_exit = (2.0 * dh_noz).sqrt();
    let spec_thrust = v_exit - v0;
    if spec_thrust <= 0.0 {
        ctx.warn(
            "배기속도가 비행속도보다 낮아 추력이 없습니다".into(),
            "Exhaust is slower than the flight speed: no thrust".into(),
        );
    }
    let thrust_n = m * spec_thrust;
    let ke_net = dh_noz - ke0;
    let q_in = m * q_in_spec;
    let eta_p = if v0 > 1.0 && spec_thrust > 0.0 {
        2.0 * v0 / (v_exit + v0)
    } else {
        0.0
    };
    let tsfc_g_kn_s = if spec_thrust > 1.0 {
        q_in_spec / LHV_JET_A1 / spec_thrust * 1e6
    } else {
        0.0
    };

    let t_src = ctx.source(cfg, t3);
    let ds = |a: &FluidState, b: &FluidState| m * (b.s_j_kg_k - a.s_j_kg_k);
    let components = vec![
        balance(
            "램 디퓨저 (Ram Diffuser)",
            "Ram Diffuser",
            0.0,
            0.0,
            t0,
            ds(&s0, &s1),
        ),
        balance(
            "축류 압축기 (Axial Compressor)",
            "Axial Compressor",
            0.0,
            -m * w_comp,
            t0,
            ds(&s1, &s2),
        ),
        balance(
            "환형 연소기 (Annular Combustor)",
            "Annular Combustor",
            q_in,
            0.0,
            t0,
            ds(&s2, &s3) - q_in / t_src,
        ),
        balance(
            "고압 터빈 (HPT Turbine)",
            "High-Pressure Turbine",
            0.0,
            m * w_comp,
            t0,
            ds(&s3, &s4),
        ),
        balance(
            "배기 노즐 (Exhaust Nozzle)",
            "Exhaust Nozzle",
            0.0,
            m * ke_net,
            t0,
            ds(&s4, &s5),
        ),
    ];
    let states = vec![
        point(
            0,
            &format!("0: 외기 유입 (M={mach:.2})"),
            &format!("0: Freestream (M={mach:.2})"),
            &s0,
        ),
        point(1, "1: 램 디퓨저 출구", "1: Diffuser Exit", &s1),
        point(2, "2: 축류 압축기 출구", "2: Compressor Exit", &s2),
        point(
            3,
            "3: 연소기 출구 (HPT 입구 TIT)",
            "3: Combustor Exit (TIT)",
            &s3,
        ),
        point(4, "4: 고압 터빈 출구", "4: Turbine Exit", &s4),
        point(
            5,
            &format!("5: 노즐 배기 (Ve={v_exit:.0} m/s)"),
            &format!("5: Nozzle Exit (Ve={v_exit:.0} m/s)"),
            &s5,
        ),
    ];
    let legs = vec![
        leg(
            "0→1 Diffuser",
            ctx.polytropic(&s0, &s1, 10),
            ctx.isentrope(&s0, p1, 8),
        ),
        leg(
            "1→2 Compressor",
            ctx.polytropic(&s1, &s2, 16),
            ctx.isentrope(&s1, p2, 12),
        ),
        leg(
            "2→3 Combustor",
            ctx.isobar(f, (p2, s2.h_j_kg), (p3, s3.h_j_kg), 16),
            Vec::new(),
        ),
        leg(
            "3→4 HPT Turbine",
            ctx.polytropic(&s3, &s4, 14),
            ctx.isentrope(&s3, p4, 10),
        ),
        leg(
            "4→5 Nozzle",
            ctx.polytropic(&s4, &s5, 14),
            ctx.isentrope(&s4, p0, 10),
        ),
        leg(
            "5→0 Exhaust",
            ctx.isobar(f, (p0, s5.h_j_kg), (p0, s0.h_j_kg), 16),
            Vec::new(),
        ),
    ];
    let totals = Totals {
        q_in_w: q_in,
        q_out_w: m * (s5.h_j_kg - s0.h_j_kg),
        w_in_w: m * w_comp,
        w_out_w: m * (w_comp + ke_net),
        t_cold_k: t0,
        t_hot_k: t3,
    };
    let no_dome = (Vec::new(), Vec::new());
    let mut res = CycleResult::power_cycle(cfg, totals, states, components, legs, no_dome);
    let eta_th = res.thermal_efficiency;
    let eta_overall = eta_th * eta_p;
    let thrust_kn = thrust_n * 1e-3;
    res.propulsion = Some(PropulsionMetrics {
        flight_mach: mach,
        flight_velocity_m_s: v0,
        exhaust_velocity_m_s: v_exit,
        specific_thrust_n_s_kg: spec_thrust,
        thrust_kn,
        propulsive_power_mw: thrust_n * v0 * 1e-6,
        tsfc_g_kn_s,
        propulsive_efficiency: eta_p,
        overall_efficiency: eta_overall,
    });
    res.summary_ko = format!(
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
    res.summary_en = format!(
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
    Ok(res)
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

/// Range of the "pressure ratio" axis that the cycle can actually realize (volume ratio for engines).
fn ratio_range(base: &CycleConfig) -> (f64, f64) {
    let p_low = base.p_low_pa.max(100.0);
    let current = (base.p_high_pa / p_low).max(2.0);
    let (lo, hi) = (0.45 * current, 1.85 * current);
    let spec = base.fluid.spec();
    let (min, max) = match base.kind {
        CycleKind::Otto => return (6.0, 22.0),
        CycleKind::Diesel => return (10.0, 26.0),
        CycleKind::Stirling => return (1.5, 8.0),
        CycleKind::Rankine => (2.6, f64::MAX),
        CycleKind::OrganicRankine => (1.5, 0.94 * spec.p_crit_pa / p_low),
        CycleKind::VaporCompression => {
            // The condensate has to stay warmer than the heat sink.
            let t_cond = base.t_sink_k + base.subcooling_k.max(0.0);
            let p_cond = saturation_pressure(base.fluid, t_cond).unwrap_or(0.0);
            ((p_cond / p_low).min(current).max(1.45), f64::MAX)
        }
        CycleKind::Turbojet => {
            // The compressor starts from the ram pressure.
            let ram = (1.0 + 0.2 * base.flight_mach.clamp(0.0, 2.5).powi(2)).powf(3.5);
            (1.6 * ram, f64::MAX)
        }
        CycleKind::Brayton | CycleKind::CombinedCycle | CycleKind::SupercriticalCo2 => {
            (1.55, f64::MAX)
        }
    };
    let lo = lo.max(min);
    (lo, hi.max(lo + 1.0).min(max.max(lo)))
}

/// Sweeps a design parameter across `n_steps` points around `base` and collects efficiency/COP/power sensitivity curves.
///
/// Points that cannot be solved, or where the solver had to change an input that is valid in `base`,
/// are left out instead of being plotted at an x value they do not represent.
pub fn sweep_cycle_parameter(
    base: &CycleConfig,
    param: CycleSweepParam,
    n_steps: usize,
) -> CycleSweepResult {
    let n = n_steps.clamp(5, 31);
    let mut points = Vec::with_capacity(n);
    let base_limited = solve_cycle_with(base, false).map_or(usize::MAX, |(_, limited)| limited);

    for i in 0..n {
        let frac = i as f64 / (n - 1) as f64;
        let mut cfg = base.clone();
        let x_val = match param {
            CycleSweepParam::PressureRatio => {
                let (lo, hi) = ratio_range(base);
                let r = lo + frac * (hi - lo);
                if matches!(
                    cfg.kind,
                    CycleKind::Otto | CycleKind::Diesel | CycleKind::Stirling
                ) {
                    cfg.compression_ratio = r;
                } else {
                    cfg.p_high_pa = base.p_low_pa * r;
                }
                r
            }
            CycleSweepParam::PeakTemperature => {
                let lo = (base.t_high_k - 120.0).max(base.t_low_k + 45.0);
                let hi = base.t_high_k + 160.0;
                let tk = lo + frac * (hi - lo);
                cfg.t_high_k = tk;
                // Keep the source above the swept temperature.
                cfg.t_source_k = base.t_source_k.max(tk);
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

        if let Ok((res, limited)) = solve_cycle_with(&cfg, false) {
            if limited > base_limited {
                continue;
            }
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

    fn cfg_with(kind: CycleKind, edit: impl FnOnce(&mut CycleConfig)) -> CycleConfig {
        let mut cfg = CycleConfig::preset(kind);
        edit(&mut cfg);
        cfg
    }

    /// Worked examples of standard textbooks (real steam / refrigerant tables, air with variable cp).
    #[test]
    fn textbook_cycles_are_reproduced() {
        let ideal = |c: &mut CycleConfig| {
            c.eta_turbine = 1.0;
            c.eta_compressor = 1.0;
            c.regenerator_effectiveness = 0.0;
            c.subcooling_k = 0.0;
            c.superheat_k = 0.0;
        };
        let rankine = |p_high: f64, t_c: f64, p_low: f64, reheat: bool| {
            cfg_with(CycleKind::Rankine, |c| {
                ideal(c);
                c.p_high_pa = p_high;
                c.t_high_k = t_c + 273.15;
                c.p_low_pa = p_low;
                c.enable_reheat = reheat;
                c.t_source_k = 1500.0;
            })
        };
        let brayton = |rp: f64, t3: f64, eta: (f64, f64), eps: f64| {
            cfg_with(CycleKind::Brayton, |c| {
                ideal(c);
                c.p_low_pa = 1.0e5;
                c.p_high_pa = rp * 1.0e5;
                c.t_low_k = 300.0;
                c.t_high_k = t3;
                (c.eta_compressor, c.eta_turbine) = eta;
                c.regenerator_effectiveness = eps;
            })
        };
        let engine = |kind: CycleKind, r: f64, t1: f64, t3: f64| {
            cfg_with(kind, |c| {
                ideal(c);
                c.p_low_pa = 1.0e5;
                c.t_low_k = t1;
                c.t_high_k = t3;
                c.compression_ratio = r;
                c.cutoff_ratio = 2.0;
            })
        };
        for (source, cfg, eta) in [
            (
                "Çengel Ex. 10-1",
                rankine(3.0e6, 350.0, 75.0e3, false),
                0.260,
            ),
            (
                "Çengel Ex. 10-3c",
                rankine(15.0e6, 600.0, 10.0e3, false),
                0.430,
            ),
            (
                "Çengel Ex. 10-4",
                rankine(15.0e6, 600.0, 10.0e3, true),
                0.450,
            ),
            (
                "Çengel Ex. 9-5",
                brayton(8.0, 1300.0, (1.0, 1.0), 0.0),
                0.426,
            ),
            (
                "Çengel Ex. 9-6",
                brayton(8.0, 1300.0, (0.80, 0.85), 0.0),
                0.266,
            ),
            (
                "Çengel Ex. 9-7",
                brayton(8.0, 1300.0, (0.80, 0.85), 0.80),
                0.369,
            ),
            (
                "Moran Ex. 9.4",
                brayton(10.0, 1400.0, (1.0, 1.0), 0.0),
                0.457,
            ),
            (
                "Çengel Ex. 9-2",
                engine(CycleKind::Otto, 8.0, 290.0, 1575.1),
                0.523,
            ),
            (
                "Moran Ex. 9.2",
                engine(CycleKind::Diesel, 18.0, 300.0, 2500.0),
                0.578,
            ),
        ] {
            let res = solve_cycle(&cfg).unwrap();
            assert!(
                (res.thermal_efficiency - eta).abs() < 0.004,
                "{source}: eta = {:.4}, textbook {eta}",
                res.thermal_efficiency
            );
        }
        // Çengel Ex. 11-1: ideal R-134a cycle between 0.14 and 0.8 MPa, COP = 3.97.
        let vcc = cfg_with(CycleKind::VaporCompression, |c| {
            ideal(c);
            c.p_low_pa = 0.14e6;
            c.p_high_pa = 0.8e6;
        });
        let cop = solve_cycle(&vcc).unwrap().cop_cooling.unwrap();
        assert!((cop - 3.97).abs() < 0.02, "COP = {cop:.3}");
    }

    #[test]
    fn presets_need_no_input_adjustment() {
        for kind in CycleKind::ALL {
            let res = solve_cycle(&CycleConfig::preset(kind)).unwrap();
            assert!(
                res.warnings_en.is_empty(),
                "{kind:?}: {:?}",
                res.warnings_en
            );
        }
    }

    /// 1st law `Q_in - Q_out = W`, 2nd law `S_gen >= 0` for every component, and Gouy-Stodola
    /// `Σ Ex_d = T0 (Q_out/T_sink - Q_in/T_source)` around the closed cycle.
    #[test]
    fn first_and_second_law_close_for_every_cycle() {
        let mut solved = 0;
        for kind in CycleKind::ALL {
            for (i, pr) in [0.5, 0.8, 1.0, 1.4, 2.0].into_iter().enumerate() {
                for dt in [-150.0, 0.0, 120.0] {
                    for eps in [0.0, 0.6, 0.98] {
                        let cfg = cfg_with(kind, |c| {
                            c.p_high_pa *= pr;
                            c.compression_ratio *= 0.7 + 0.15 * i as f64;
                            c.t_high_k += dt;
                            c.regenerator_effectiveness = eps;
                            c.enable_reheat = i % 2 == 0;
                            c.eta_turbine = 0.75 + 0.05 * i as f64;
                            c.t_source_k += 200.0;
                            c.t_sink_k -= 10.0;
                        });
                        let Ok(res) = solve_cycle(&cfg) else {
                            continue;
                        };
                        solved += 1;
                        let tol = 1e-6 * (res.q_in_w.abs() + res.net_power_w.abs());
                        let tag = format!("{kind:?} pr {pr} dt {dt} eps {eps}");
                        let first = res.q_in_w - res.q_out_w - res.net_power_w;
                        assert!(first.abs() < tol, "{tag}: 1st law residual {first} W");
                        let work: f64 = res.components.iter().map(|c| c.w_dot_w).sum();
                        assert!((work - res.net_power_w).abs() < tol, "{tag}: work {work}");
                        for c in &res.components {
                            assert!(
                                c.exergy_destruction_w > -tol,
                                "{tag}: {} destroys {} W",
                                c.name_en,
                                c.exergy_destruction_w
                            );
                        }
                        let no_reservoir_change = !res
                            .warnings_en
                            .iter()
                            .any(|w| w.contains("source") || w.contains("sink"));
                        if kind != CycleKind::Turbojet && no_reservoir_change {
                            let s_gen = res.q_out_w / cfg.t_sink_k - res.q_in_w / cfg.t_source_k;
                            let total = res.total_exergy_destruction_w;
                            assert!(
                                (total - T0_DEAD_K * s_gen).abs() < tol,
                                "{tag}: exergy {total} vs T0·S_gen {}",
                                T0_DEAD_K * s_gen
                            );
                        }
                    }
                }
            }
        }
        assert!(solved > 400, "only {solved} of 450 cases solved");
    }

    #[test]
    fn reheat_raises_rankine_efficiency_and_dries_the_exhaust() {
        let cfg = CycleConfig::preset(CycleKind::Rankine);
        let with = solve_cycle(&cfg).unwrap();
        let without = solve_cycle(&cfg_with(CycleKind::Rankine, |c| c.enable_reheat = false));
        let without = without.unwrap();
        assert!(
            with.thermal_efficiency > without.thermal_efficiency + 0.005,
            "reheat {:.4} vs simple {:.4}",
            with.thermal_efficiency,
            without.thermal_efficiency
        );
        let x = |r: &CycleResult| r.states.last().unwrap().state.quality.unwrap();
        assert!(x(&with) > x(&without) + 0.05);
    }

    /// CO2 at 20 MPa has a much larger cp than at 7.7 MPa, so the recuperator is limited by the hot
    /// stream; heating the cold side by `eps (h(p2,T4) - h2)` would make the streams cross.
    #[test]
    fn sco2_recuperator_has_no_temperature_cross() {
        let cfg = cfg_with(CycleKind::SupercriticalCo2, |c| {
            c.regenerator_effectiveness = 0.98
        });
        let res = solve_cycle(&cfg).unwrap();
        let st = |name: &str| {
            let p = res.states.iter().find(|p| p.name_en.starts_with(name));
            p.unwrap().state.clone()
        };
        let (cold_in, cold_out, hot_in, hot_out) = (st("2:"), st("2r:"), st("4:"), st("4r:"));
        assert!(
            hot_out.t_k >= cold_in.t_k,
            "{} < {}",
            hot_out.t_k,
            cold_in.t_k
        );
        let q = cold_out.h_j_kg - cold_in.h_j_kg;
        for i in 0..=40 {
            let x = i as f64 / 40.0;
            let hot = state_ph(FluidKind::CO2, hot_in.p_pa, hot_out.h_j_kg + x * q).unwrap();
            let cold = state_ph(FluidKind::CO2, cold_in.p_pa, cold_in.h_j_kg + x * q).unwrap();
            assert!(
                hot.t_k > cold.t_k,
                "cross at {x}: {} vs {}",
                hot.t_k,
                cold.t_k
            );
        }
    }

    #[test]
    fn hrsg_respects_the_evaporator_pinch() {
        let res = solve_cycle(&CycleConfig::preset(CycleKind::CombinedCycle)).unwrap();
        let gas = |i: usize| &res.states[i].state;
        let (inlet, stack) = (gas(3), gas(4));
        let m_gas = res.config.mass_flow_kg_s;
        let hrsg = res.components.iter().find(|c| c.name_en.contains("HRSG"));
        let name = &hrsg.unwrap().name_en;
        let m_steam: f64 = name
            .split("Steam ")
            .nth(1)
            .and_then(|s| s.split(' ').next())
            .and_then(|s| s.parse().ok())
            .unwrap();
        // Heat needed above the evaporator inlet: 60 bar steam from saturated liquid.
        let sat = saturation_at_p(FluidKind::Water, 6.0e6).unwrap();
        let live = state_pt(FluidKind::Water, 6.0e6, inlet.t_k - 35.0).unwrap();
        let h_gas = inlet.h_j_kg - m_steam * (live.h_j_kg - sat.liquid.h_j_kg) / m_gas;
        let t_gas = state_ph(FluidKind::Air, inlet.p_pa, h_gas).unwrap().t_k;
        assert!(
            t_gas > sat.t_sat_k + 7.0,
            "gas {t_gas:.1} K at the {:.1} K evaporator inlet",
            sat.t_sat_k
        );
        assert!(stack.t_k >= 388.1 && stack.t_k < sat.t_sat_k);
    }

    #[test]
    fn diesel_uses_cutoff_ratio_and_peak_temperature_limit() {
        let run = |rc: f64| {
            let cfg = cfg_with(CycleKind::Diesel, |c| {
                c.cutoff_ratio = rc;
                c.eta_turbine = 1.0;
                c.eta_compressor = 1.0;
            });
            solve_cycle(&cfg).unwrap()
        };
        let ratio = |r: &CycleResult| r.states[2].state.v_m3_kg / r.states[1].state.v_m3_kg;
        for rc in [1.5, 2.0] {
            let res = run(rc);
            assert!(
                (ratio(&res) - rc).abs() < 1e-6,
                "rc {rc} -> {}",
                ratio(&res)
            );
            assert!(res.warnings_en.is_empty());
        }
        assert!(run(1.5).thermal_efficiency > run(2.0).thermal_efficiency);
        // A cutoff that would exceed t_high_k is shortened, and says so.
        let hot = run(3.0);
        assert!((hot.states[2].state.t_k - 2150.0).abs() < 1e-6);
        assert!(hot.summary_en.contains("peak-temperature limit"));
    }

    #[test]
    fn ideal_stirling_reaches_carnot_only_with_perfect_regeneration() {
        let run = |eps: f64| {
            let cfg = cfg_with(CycleKind::Stirling, |c| {
                c.eta_turbine = 1.0;
                c.eta_compressor = 1.0;
                c.regenerator_effectiveness = eps;
            });
            solve_cycle(&cfg).unwrap()
        };
        let best = run(0.98);
        assert!(best.second_law_efficiency > 0.95 && best.second_law_efficiency < 1.0);
        assert!(run(0.0).thermal_efficiency < 0.6 * best.thermal_efficiency);
    }

    #[test]
    fn changed_inputs_are_reported() {
        let cfg = cfg_with(CycleKind::Rankine, |c| c.t_high_k = 400.0);
        let res = solve_cycle(&cfg).unwrap();
        assert!(
            res.warnings_en[0].contains("Turbine inlet temperature"),
            "{:?}",
            res.warnings_en
        );
        assert!(res.summary_ko.contains("터빈 입구 온도") && res.summary_en.contains('⚠'));

        let cfg = cfg_with(CycleKind::OrganicRankine, |c| c.fluid = FluidKind::Air);
        assert!(solve_cycle(&cfg).unwrap().summary_en.contains("R-1234yf"));

        let cfg = cfg_with(CycleKind::Turbojet, |c| {
            c.t_high_k = 700.0;
            c.p_high_pa = 1.5e6;
        });
        assert!(
            solve_cycle(&cfg).is_err(),
            "turbine cannot drive this compressor"
        );

        let cfg = cfg_with(CycleKind::Brayton, |c| c.t_high_k = f64::NAN);
        assert!(solve_cycle(&cfg).is_err());
    }

    #[test]
    fn result_without_warning_fields_still_deserializes() {
        let res = solve_cycle(&CycleConfig::preset(CycleKind::Otto)).unwrap();
        let mut json = serde_json::to_value(&res).unwrap();
        let map = json.as_object_mut().unwrap();
        map.remove("warnings_ko");
        map.remove("warnings_en");
        let back: CycleResult = serde_json::from_value(json).unwrap();
        assert!(back.warnings_ko.is_empty());
    }

    #[test]
    fn sweep_points_carry_the_ratio_that_was_solved() {
        for kind in CycleKind::ALL {
            let base = CycleConfig::preset(kind);
            let sw = sweep_cycle_parameter(&base, CycleSweepParam::PressureRatio, 11);
            assert!(sw.points.len() >= 9, "{kind:?}: {} points", sw.points.len());
            let eta = |i: usize| sw.points[i].thermal_eff_pct;
            for i in 1..sw.points.len() {
                assert!(sw.points[i].x_value > sw.points[i - 1].x_value);
                assert!(
                    (eta(i) - eta(i - 1)).abs() > 1e-9
                        || (sw.points[i].net_power_kw - sw.points[i - 1].net_power_kw).abs() > 1e-9,
                    "{kind:?}: flat between {} and {}",
                    sw.points[i - 1].x_value,
                    sw.points[i].x_value
                );
            }
        }
    }
}
