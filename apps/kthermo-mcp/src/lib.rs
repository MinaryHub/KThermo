#![recursion_limit = "512"]
//! `kthermo-mcp`: Model Context Protocol (MCP) server for KThermo + Kreate bidirectional thermal engineering.
//!
//! Works in **two seamless modes**:
//! 1. **Live GUI Sync Mode**: If the `KThermo` desktop app is running (`bridge.json`), updates the live 3D viewport
//!    & cycle charts on the user's screen and supports `capture_thermal_viewport` PNG image return!
//! 2. **Headless Solver Mode**: Even when `KThermo` GUI is closed, executes every thermodynamic EOS, cycle,
//!    heat-exchanger, 3D FEA/FVM solver, `.glb` thermal mesh export, and live `Kreate` bridge tool directly in-process!

use std::path::Path;

use serde_json::{json, Value};

use kthermo_core::benchmarks::{export_vv_certificate_html, run_vv_benchmarks};
use kthermo_core::cfd3d::{solve_cfd_3d_navier_stokes, Cfd3DConfig};
use kthermo_core::cfd_channel::CfdFlowAxis;
use kthermo_core::cycles::{
    solve_cycle, sweep_cycle_parameter, CycleConfig, CycleKind, CycleSweepParam,
};
use kthermo_core::doe::{
    build_doe_template_scenarios, export_doe_csv, export_doe_html, run_doe_matrix, DoeTemplate,
};
use kthermo_core::export_cae::{export_fmi2_model, export_pdf_report, export_vtk_volume};
use kthermo_core::flow_network::{default_ev_manifold_branches, solve_parallel_flow_network};
use kthermo_core::fluids::{
    estimate_convection_h, state_ph, state_ps, state_pt, state_px, state_tx, FluidKind,
};
use kthermo_core::hx::{
    evaluate_heatsink, optimize_heatsink, solve_heat_exchanger, HeatExchangerSpec, HeatsinkParams,
    HxFlowArrangement,
};
use kthermo_core::industry_physics::{
    compute_pcb_effective_k, extract_delphi_ctm, simulate_battery_thermal_runaway,
    solve_joule_heating, BatteryRunawayConfig, JouleHeatingSpec, PcbViaSpec,
};
use kthermo_core::jedec::export_jedec_csv;
use kthermo_core::materials::{SolidMaterial, SolidMaterialId};
use kthermo_core::mesh3d::{
    export_thermal_glb, export_thermal_obj, import_cad_assembly_with_unit, BatteryColdplateSpec,
    BodyPart, CadLengthUnit, FaceBoundaryKind, FaceBoundaryPatch, FaceSide, HeatLoadProfile,
    ThermalPreset3D, ThermalProbe, ThermalScene3D, VolumeShape,
};
use kthermo_core::optimize_uq::{
    run_monte_carlo_uq, run_pareto_optimization, MonteCarloUqConfig, ParetoOptConfig,
};
use kthermo_core::psychrometrics::{
    psychro_from_tdb_rh, psychro_from_tdb_twb, psychro_from_tdb_w, solve_hvac_adiabatic_mixing,
    solve_hvac_coil,
};
use kthermo_core::radiation_s2s::analyze_scene_s2s_radiation;
use kthermo_core::reliability::{
    calibrate_thermal_model, export_spice_netlist, extract_rc_thermal_network,
    solve_fan_operating_point, FanCurvePreset, MeasuredProbePoint,
};
use kthermo_core::report::{export_thermal_csv, export_thermal_html_report};
use kthermo_core::solver3d::{
    closed_loop_heatsink_optimize, run_mesh_convergence_study, sample_line_profile,
    solve_thermal_3d,
};
use kthermo_core::topology_opt::{run_thermal_topology_opt, TopologyOptConfig};
use kthermo_core::ColormapKind;
use kthermo_kreate::bridge_client::infer_material_from_name;
use kthermo_kreate::bridge_client::{
    capture_kreate_viewport, contacts_to_thermal_interfaces, detect_kreate_contacts,
    discover_kreate, pull_bodies_from_kreate, push_battery_coldplate_to_kreate,
    push_flow_overlay_to_kreate, push_heat_exchanger_to_kreate, push_heatsink_to_kreate,
    push_hotspot_markers_to_kreate, push_thermal_colors_to_kreate, push_thermal_glb_to_kreate,
    push_topology_to_kreate,
};
use kthermo_kreate::local_bridge::try_call_live_kthermo_gui;
use kthermo_kreate::native_io::{is_kreate_native_extension, load_kreate_or_cad_file};

pub const PROTOCOL_VERSION: &str = "2025-06-18";
const KNOWN_VERSIONS: [&str; 3] = ["2025-06-18", "2025-03-26", "2024-11-05"];

const INSTRUCTIONS: &str = "KThermo is an enterprise-grade thermodynamics, ASHRAE HVAC psychrometrics, 3D FEA/FVM + 3D Navier-Stokes CFD, S2S radiation, EV battery runaway, NSGA-II Pareto optimization, Monte Carlo UQ, and 3D SIMP thermal topology optimization simulator integrated with Kreate 3D CAD. \
All inputs and outputs use SI units (Pa, K, m, W, J/kg, J/(kg·K)) alongside Celsius convenience fields. \
Use `fluid_state` for real-fluid properties, `solve_cycle` & `parametric_cycle_sweep` for 10 power/propulsion/heat-pump cycles, \
`solve_3d_thermal`, `run_cfd_3d_navier_stokes`, `run_s2s_radiation`, `run_battery_thermal_runaway`, \
`run_pareto_optimization`, `run_monte_carlo_uq`, `run_topology_optimization`, and `export_cae_artifacts` (VTK/FMI 2.0/PDF).";

pub fn tools() -> Value {
    json!([
        {
            "name": "fluid_state",
            "description": "Evaluates real-fluid thermodynamic and transport properties (Peng-Robinson + IAPWS/Wagner saturation dome) for Water, Air, R134a, R410A, R1234yf, CO2, Ammonia, Nitrogen, Hydrogen, or Methane. Supported flash pairs: PT (p_pa + t_k), PH (p_pa + h_j_kg), PS (p_pa + s_j_kg_k), PX (p_pa + quality), TX (t_k + quality).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "fluid": { "type": "string", "description": "Water, Air, R134a, R410A, R1234yf, CO2, Ammonia, Nitrogen, Hydrogen, Methane" },
                    "pair": { "type": "string", "enum": ["PT", "PH", "PS", "PX", "TX"], "default": "PT" },
                    "p_pa": { "type": "number", "description": "Pressure in Pascals [Pa]" },
                    "t_k": { "type": "number", "description": "Temperature in Kelvin [K]" },
                    "h_j_kg": { "type": "number", "description": "Specific enthalpy [J/kg]" },
                    "s_j_kg_k": { "type": "number", "description": "Specific entropy [J/(kg·K)]" },
                    "quality": { "type": "number", "minimum": 0.0, "maximum": 1.0, "description": "Vapor quality x (0..1)" }
                },
                "required": ["fluid"]
            },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "estimate_convection",
            "description": "Computes convective heat transfer coefficient h [W/(m^2·K)], Reynolds, Prandtl, and Nusselt numbers using Churchill-Chu (natural), Pohlhausen/Colburn (external forced), or Gnielinski (internal pipe) correlations.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "fluid": { "type": "string", "default": "Air" },
                    "p_pa": { "type": "number", "default": 101325.0 },
                    "t_bulk_k": { "type": "number", "default": 298.15 },
                    "t_surface_k": { "type": "number", "default": 343.15 },
                    "velocity_m_s": { "type": "number", "default": 2.5, "description": "0 for natural convection" },
                    "char_length_m": { "type": "number", "default": 0.08 },
                    "internal_pipe": { "type": "boolean", "default": false }
                }
            },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "solve_cycle",
            "description": "Solves a complete thermodynamic power or refrigeration/heat-pump cycle (Rankine, Brayton, CombinedCycle/CCGT, SupercriticalCo2/sCO2, OrganicRankine/ORC, VaporCompression, Otto, Diesel, Stirling) with real-fluid properties, 1st-law efficiency/COP, and 2nd-law component exergy destruction. Updates KThermo GUI live if running.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "kind": { "type": "string", "enum": ["Rankine", "Brayton", "CombinedCycle", "SupercriticalCo2", "OrganicRankine", "VaporCompression", "Otto", "Diesel", "Stirling"] },
                    "fluid": { "type": "string", "description": "Optional override fluid (e.g. Water, Air, R134a, R410A, R1234yf, CO2, Hydrogen)" },
                    "mass_flow_kg_s": { "type": "number" },
                    "p_high_pa": { "type": "number" },
                    "p_low_pa": { "type": "number" },
                    "t_high_k": { "type": "number" },
                    "t_low_k": { "type": "number" },
                    "eta_turbine": { "type": "number" },
                    "eta_compressor": { "type": "number" },
                    "regenerator_effectiveness": { "type": "number" },
                    "enable_reheat": { "type": "boolean" },
                    "superheat_k": { "type": "number" },
                    "subcooling_k": { "type": "number" },
                    "compression_ratio": { "type": "number" },
                    "cutoff_ratio": { "type": "number" }
                },
                "required": ["kind"]
            }
        },
        {
            "name": "parametric_cycle_sweep",
            "description": "Runs a multi-point parametric sensitivity sweep on any of the 9 thermodynamic cycles across PressureRatio, PeakTemperature, TurbineEfficiency, or RegeneratorEffectiveness, returning efficiency, 2nd-law efficiency, COP, and net power curves.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "kind": { "type": "string", "enum": ["Rankine", "Brayton", "CombinedCycle", "SupercriticalCo2", "OrganicRankine", "VaporCompression", "Otto", "Diesel", "Stirling"], "default": "CombinedCycle" },
                    "param": { "type": "string", "enum": ["PressureRatio", "PeakTemperature", "TurbineEfficiency", "RegeneratorEffectiveness"], "default": "PressureRatio" },
                    "n_steps": { "type": "integer", "minimum": 3, "maximum": 31, "default": 11 }
                }
            },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "psychrometric_state",
            "description": "Computes ASHRAE moist-air psychrometric properties (T_db, RH, T_wb, T_dp, humidity ratio W, enthalpy h, specific volume v, ASHRAE 55 comfort check), optional HVAC cooling/dehumidification coil load (sensible, latent, SHR, condensate kg/h), or adiabatic mixing with a second air stream.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "t_db_c": { "type": "number", "default": 32.0, "description": "Dry-bulb temperature [°C]" },
                    "rh_pct": { "type": "number", "description": "Relative humidity [%], 0..100 (default 60 if neither w_g_kg nor t_wb_c is given)" },
                    "w_g_kg": { "type": "number", "description": "Optional humidity ratio W [g_water/kg_dry_air]" },
                    "t_wb_c": { "type": "number", "description": "Optional wet-bulb temperature [°C]" },
                    "p_total_pa": { "type": "number", "default": 101325.0 },
                    "coil_surface_t_c": { "type": "number", "description": "Optional cooling/heating coil ADP temperature [°C] to evaluate HVAC coil duty" },
                    "coil_bypass_factor": { "type": "number", "default": 0.15 },
                    "air_flow_m3_s": { "type": "number", "default": 1.0 },
                    "mix_t_db_c": { "type": "number", "description": "Optional second stream dry-bulb [°C] for adiabatic mixing" },
                    "mix_rh_pct": { "type": "number", "description": "Optional second stream RH [%] for adiabatic mixing" },
                    "mix_ratio_stream2": { "type": "number", "default": 0.25, "description": "Mass fraction of second stream (0..1)" }
                }
            },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "design_heat_exchanger",
            "description": "Solves a CounterFlow, ParallelFlow, ShellAndTube1_2, or CrossFlowUnmixed heat exchanger using exact epsilon-NTU and LMTD methods.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "arrangement": { "type": "string", "enum": ["CounterFlow", "ParallelFlow", "ShellAndTube1_2", "CrossFlowUnmixed"], "default": "CounterFlow" },
                    "t_hot_in_k": { "type": "number", "default": 363.15 },
                    "m_dot_hot_kg_s": { "type": "number", "default": 1.2 },
                    "cp_hot_j_kg_k": { "type": "number", "default": 4184.0 },
                    "t_cold_in_k": { "type": "number", "default": 293.15 },
                    "m_dot_cold_kg_s": { "type": "number", "default": 1.5 },
                    "cp_cold_j_kg_k": { "type": "number", "default": 4184.0 },
                    "u_overall_w_m2_k": { "type": "number", "default": 850.0 },
                    "area_m2": { "type": "number", "default": 8.5 }
                }
            }
        },
        {
            "name": "optimize_heatsink",
            "description": "Evaluates and optimizes a finned plate heatsink (Aluminum6063 or CopperC10200) to minimize thermal resistance R_theta [K/W] and peak base temperature for a given footprint, heat load [W], and air velocity [m/s].",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "base_width_m": { "type": "number", "default": 0.08 },
                    "base_length_m": { "type": "number", "default": 0.08 },
                    "base_thickness_m": { "type": "number", "default": 0.005 },
                    "fin_height_m": { "type": "number", "default": 0.032 },
                    "material": { "type": "string", "default": "Aluminum6063" },
                    "heat_load_w": { "type": "number", "default": 65.0 },
                    "t_ambient_k": { "type": "number", "default": 298.15 },
                    "air_velocity_m_s": { "type": "number", "default": 2.5 }
                }
            }
        },
        {
            "name": "optimize_3d_heatsink_loop",
            "description": "Runs an automated closed-loop 3D FVM (+ optional conjugate CFD) heatsink optimizer searching fin count and fin height to satisfy target_max_temp_c and optional max_pressure_drop_pa at minimum metal mass. Automatically updates KThermo GUI and pushes the winning 3D heatsink into Kreate if running.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "heat_load_w": { "type": "number", "default": 65.0 },
                    "target_max_temp_c": { "type": "number", "default": 75.0 },
                    "max_pressure_drop_pa": { "type": "number", "description": "Optional CFD pressure drop ceiling [Pa]" },
                    "enable_cfd": { "type": "boolean", "default": true },
                    "air_velocity_m_s": { "type": "number", "default": 2.8 },
                    "material": { "type": "string", "default": "Aluminum6063" },
                    "push_to_kreate": { "type": "boolean", "default": true }
                }
            }
        },
        {
            "name": "solve_3d_thermal",
            "description": "Runs the 3D FVM/FEA steady-state or transient heat transfer solver (conduction k(T) + interfacial TIM contact resistance + per-face BCs + conjugate channel CFD pressure drop & fluid heating + Stefan-Boltzmann T^4 radiation + thermo-elastic stress) on a preset or external .stl/.obj CAD mesh.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset": { "type": "string", "enum": ["CpuFinnedHeatsink", "BatteryPackCooling", "InsulatedSteamPipe", "MultiChipPcb"], "default": "CpuFinnedHeatsink" },
                    "mesh_path": { "type": "string", "description": "Optional path to .obj or .stl CAD file to solve instead of preset" },
                    "material": { "type": "string", "description": "Material name when solving mesh_path (e.g. Aluminum6063, CopperC10200, Stainless304)" },
                    "heat_power_w": { "type": "number", "description": "Optional override total heat power [W]" },
                    "t_ambient_k": { "type": "number", "description": "Ambient coolant temperature [K]" },
                    "h_conv_w_m2_k": { "type": "number", "description": "Convective heat transfer coefficient [W/(m^2·K)]" },
                    "enable_radiation": { "type": "boolean", "default": true },
                    "grid_resolution": { "type": "integer", "minimum": 16, "maximum": 80, "default": 36 },
                    "transient_duration_s": { "type": "number", "default": 0.0, "description": "0 for steady-state, >0 for transient Crank-Nicolson" },
                    "transient_dt_s": { "type": "number", "default": 2.0 },
                    "contact_resistance_m2_k_w": { "type": "number", "default": 0.0, "description": "Default inter-body contact thermal resistance R''_c [m^2·K/W] (e.g. 2.5e-5 for TIM)" },
                    "enable_cfd": { "type": "boolean", "default": false, "description": "Enable conjugate channel CFD velocity, developing h(x), fluid heating, and pressure drop" },
                    "cfd_fluid": { "type": "string", "default": "Air", "description": "Air or Water" },
                    "cfd_velocity_m_s": { "type": "number", "default": 2.8 },
                    "cfd_axis": { "type": "string", "enum": ["PosX", "NegX", "PosY", "NegY"], "default": "PosY" },
                    "cad_unit": {
                        "type": "string",
                        "enum": ["AutoDetect", "mm", "m", "in"],
                        "default": "AutoDetect",
                        "description": "CAD length unit when loading mesh_path (.stl/.obj); AutoDetect converts >5.0 bounds from mm to m"
                    },
                    "face_bcs": {
                        "type": "array",
                        "description": "Optional per-face boundary conditions: [{side:'PosZ', kind:'HeatFlux'|'FixedTemp'|'Convection'|'Adiabatic', value:5000, body_name:'*'}]",
                        "items": { "type": "object" }
                    }
                }
            }
        },
        {
            "name": "pull_kreate_and_solve",
            "description": "Connects directly to a running Kreate 3D CAD instance via Kreate's local bridge.json socket, pulls selected/visible 3D mesh objects in world metres, auto-detects touching thermal contacts via Kreate's `overlaps` engine, runs 3D thermal FEA/FVM, and optionally colors the objects inside Kreate by simulated temperature!",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "only_selected": { "type": "boolean", "default": true },
                    "default_material": { "type": "string", "default": "Aluminum6063" },
                    "heat_power_w": { "type": "number", "default": 50.0 },
                    "t_ambient_k": { "type": "number", "default": 298.15 },
                    "h_conv_w_m2_k": { "type": "number", "default": 20.0 },
                    "grid_resolution": { "type": "integer", "default": 36 },
                    "detect_contacts": { "type": "boolean", "default": true },
                    "contact_resistance_m2_k_w": { "type": "number", "default": 2.5e-5 },
                    "apply_colors_in_kreate": { "type": "boolean", "default": true }
                }
            }
        },
        {
            "name": "detect_kreate_thermal_contacts",
            "description": "Queries a running Kreate instance via its exact surface `overlaps` engine to discover touching part pairs (for TIM contact thermal resistance mapping) and crossing geometric interferences.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "tolerance_m": { "type": "number", "default": 0.001 },
                    "only_selected": { "type": "boolean", "default": false }
                }
            },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "push_heatsink_to_kreate",
            "description": "Generates or optimizes a 3D parametric finned heatsink + CPU die assembly and pushes `kreate.ops.*` commands live into a running Kreate 3D CAD viewport (each part undoable in Kreate).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "optimize_fins": { "type": "boolean", "default": true },
                    "base_width_m": { "type": "number", "default": 0.08 },
                    "base_length_m": { "type": "number", "default": 0.08 },
                    "base_thickness_m": { "type": "number", "default": 0.005 },
                    "fin_height_m": { "type": "number", "default": 0.032 },
                    "fin_thickness_m": { "type": "number", "default": 0.0018 },
                    "fin_count": { "type": "integer", "default": 11 },
                    "material": { "type": "string", "default": "Aluminum6063" },
                    "heat_load_w": { "type": "number", "default": 65.0 },
                    "air_velocity_m_s": { "type": "number", "default": 2.5 }
                }
            }
        },
        {
            "name": "push_battery_coldplate_to_kreate",
            "description": "Generates a parametric EV cylindrical battery module (rows × cols 21700/18650 cells + aluminum liquid cold-plate + inlet/outlet coolant manifold pipes), pushes it live into Kreate as a single undoable assembly, and returns the coupled 3D FVM thermal solution.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "rows": { "type": "integer", "minimum": 1, "maximum": 6, "default": 2 },
                    "cols": { "type": "integer", "minimum": 1, "maximum": 6, "default": 4 },
                    "heat_per_cell_w": { "type": "number", "default": 10.0 },
                    "hotspot_multiplier": { "type": "number", "default": 2.4 },
                    "coolant_temp_c": { "type": "number", "default": 22.0 },
                    "push_to_kreate": { "type": "boolean", "default": true }
                }
            }
        },
        {
            "name": "push_heat_exchanger_to_kreate",
            "description": "Solves an epsilon-NTU / LMTD heat exchanger and builds a matching 3D Shell-and-Tube Heat Exchanger CAD assembly (outer shell, 7-tube copper bundle, 4 hot/cold nozzles) directly inside Kreate.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "t_hot_in_k": { "type": "number", "default": 363.15 },
                    "t_cold_in_k": { "type": "number", "default": 293.15 },
                    "u_overall_w_m2_k": { "type": "number", "default": 850.0 },
                    "area_m2": { "type": "number", "default": 8.5 }
                }
            }
        },
        {
            "name": "push_thermal_overlay_to_kreate",
            "description": "Solves 3D thermal distribution and pushes both a continuous per-vertex FLIR thermal heatmap `.glb` (via Kreate `import`) and 3D hotspot marker pins (at exact T_max XYZ coordinates) live into Kreate.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset": { "type": "string", "enum": ["CpuFinnedHeatsink", "BatteryPackCooling", "InsulatedSteamPipe", "MultiChipPcb", "JetEngineTurbineBlade", "SealedChargerAdapter", "HighPowerLedLamp", "LaptopHeatpipeCooler", "MotorDriverEnclosure"], "default": "CpuFinnedHeatsink" },
                    "colormap": { "type": "string", "enum": ["Ironbow", "Turbo", "Inferno", "Viridis", "Coolwarm"], "default": "Ironbow" },
                    "include_hotspot_pins": { "type": "boolean", "default": true }
                }
            }
        },
        {
            "name": "push_topology_to_kreate",
            "description": "Runs 3D SIMP thermal topology optimization (organic conductive heat spreader) and imports the temperature-colored 3D mesh `.glb` straight into a running Kreate scene (single undoable step).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "volume_fraction": { "type": "number", "default": 0.35, "description": "Target solid volume fraction (0.18..0.65)" },
                    "iterations": { "type": "integer", "default": 14, "description": "SIMP optimization iterations (8..24)" },
                    "colormap": { "type": "string", "enum": ["Ironbow", "Turbo", "Inferno", "Viridis", "Coolwarm"], "default": "Ironbow" }
                }
            }
        },
        {
            "name": "push_flow_overlay_to_kreate",
            "description": "Solves 3D thermal + conjugate CFD and exports 3D colored CFD velocity streamtubes and/or heat-flux streamlines as a binary `.glb` imported directly into Kreate.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset": { "type": "string", "enum": ["CpuFinnedHeatsink", "BatteryPackCooling", "InsulatedSteamPipe", "MultiChipPcb", "JetEngineTurbineBlade", "SealedChargerAdapter", "HighPowerLedLamp", "LaptopHeatpipeCooler", "MotorDriverEnclosure"], "default": "CpuFinnedHeatsink" },
                    "include_cfd": { "type": "boolean", "default": true },
                    "include_flux": { "type": "boolean", "default": true },
                    "inlet_velocity_m_s": { "type": "number", "default": 3.5 }
                }
            }
        },
        {
            "name": "capture_kreate_viewport",
            "description": "Captures a PNG screenshot directly from a running Kreate 3D CAD viewport via Kreate's `capture` bridge RPC (returns MCP image content for side-by-side CAD + thermal inspection).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Optional absolute path to save the PNG" }
                }
            },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "export_thermal_mesh",
            "description": "Solves 3D thermal distribution and writes a Kreate-compatible Binary glTF 2.0 (`.glb`) or Wavefront `.obj` file with per-vertex thermal colormap (`COLOR_0`).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "output_path": { "type": "string", "description": "Absolute output path ending in .glb or .obj" },
                    "preset": { "type": "string", "enum": ["CpuFinnedHeatsink", "BatteryPackCooling", "InsulatedSteamPipe", "MultiChipPcb"], "default": "CpuFinnedHeatsink" },
                    "colormap": { "type": "string", "enum": ["Ironbow", "Turbo", "Inferno", "Viridis", "Coolwarm"], "default": "Ironbow" }
                },
                "required": ["output_path"]
            }
        },
        {
            "name": "export_thermal_report",
            "description": "Solves a 3D thermal + optional conjugate CFD / transient simulation and writes a self-contained HTML engineering report (with inline SVG transient/CFD charts, KPIs, and safety tables) and/or Excel-compatible UTF-8 CSV.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "html_path": { "type": "string", "description": "Optional output path for HTML report (.html)" },
                    "csv_path": { "type": "string", "description": "Optional output path for CSV table (.csv)" },
                    "preset": { "type": "string", "enum": ["CpuFinnedHeatsink", "BatteryPackCooling", "InsulatedSteamPipe", "MultiChipPcb"], "default": "CpuFinnedHeatsink" },
                    "enable_cfd": { "type": "boolean", "default": true },
                    "cfd_velocity_m_s": { "type": "number", "default": 3.0 },
                    "transient_duration_s": { "type": "number", "default": 0.0 },
                    "contact_resistance_m2_k_w": { "type": "number", "default": 0.0 }
                }
            }
        },
        {
            "name": "capture_thermal_viewport",
            "description": "Captures a PNG image of the live KThermo 3D thermal viewport if the KThermo desktop app is open on screen (returns MCP image content + thermal summary).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Optional absolute path to also save the PNG" }
                }
            },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "mesh_convergence_study",
            "description": "Runs an ASME V&V 20 multi-grid mesh convergence study (Coarse -> Medium -> Fine) on a 3D thermal preset and computes Richardson-extrapolated asymptotic T_max and Fine-Grid Convergence Index (GCI_fine %).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset": {
                        "type": "string",
                        "enum": ["CpuFinnedHeatsink", "BatteryPackCooling", "InsulatedSteamPipe", "MultiChipPcb"],
                        "default": "CpuFinnedHeatsink"
                    },
                    "resolutions": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 14, "maximum": 72 },
                        "default": [20, 30, 42],
                        "description": "Ascending grid resolutions along longest axis"
                    }
                }
            },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "sample_thermal_probes",
            "description": "Evaluates named 3D virtual thermocouple probes via trilinear interpolation and extracts a 1D centerline temperature profile T(x/y/z) [mm -> °C].",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset": {
                        "type": "string",
                        "enum": ["CpuFinnedHeatsink", "BatteryPackCooling", "InsulatedSteamPipe", "MultiChipPcb"],
                        "default": "CpuFinnedHeatsink"
                    },
                    "grid_resolution": { "type": "integer", "minimum": 16, "maximum": 72, "default": 32 },
                    "probes": {
                        "type": "array",
                        "description": "Optional custom thermocouple locations: [{name:'TC_Custom', pos_mm:[x,y,z]}]",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": { "type": "string" },
                                "pos_mm": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 }
                            }
                        }
                    },
                    "line_axis": { "type": "string", "enum": ["X", "Y", "Z"], "default": "X" },
                    "n_samples": { "type": "integer", "minimum": 8, "maximum": 100, "default": 32 }
                }
            },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "audit_thermal_design",
            "description": "Performs a production PASS / MARGINAL / FAIL engineering design audit checking peak temperature limit & safety margin, thermo-elastic stress Factor of Safety (FoS), optional CFD pressure-drop ceiling, and FVM energy conservation.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset": {
                        "type": "string",
                        "enum": ["CpuFinnedHeatsink", "BatteryPackCooling", "InsulatedSteamPipe", "MultiChipPcb"],
                        "default": "CpuFinnedHeatsink"
                    },
                    "target_max_temp_c": { "type": "number", "description": "Optional explicit maximum allowable temperature [°C] (overrides material limits)" },
                    "min_temp_margin_c": { "type": "number", "default": 10.0 },
                    "min_stress_fos": { "type": "number", "default": 1.5 },
                    "max_pressure_drop_pa": { "type": "number", "description": "Optional maximum allowable CFD pressure drop [Pa]" },
                    "enable_cfd": { "type": "boolean", "default": false },
                    "cfd_velocity_m_s": { "type": "number", "default": 2.8 },
                    "grid_resolution": { "type": "integer", "minimum": 16, "maximum": 72, "default": 32 }
                }
            },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "import_cad_inspect",
            "description": "Parses an ISO-10303 STEP (.step/.stp), IGES (.iges/.igs), STL, or OBJ CAD file, auto-detects embedded length units & multi-body solids, reports triangle counts/bounding dimensions, and optionally runs a 3D thermal solve.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Absolute path to .step/.stp/.iges/.igs/.stl/.obj file" },
                    "cad_unit": { "type": "string", "enum": ["AutoDetect", "mm", "m", "in"], "default": "AutoDetect" },
                    "solve_thermal": { "type": "boolean", "default": false },
                    "heat_power_w": { "type": "number", "default": 45.0 },
                    "grid_resolution": { "type": "integer", "minimum": 16, "maximum": 64, "default": 28 }
                },
                "required": ["path"]
            }
        },
        {
            "name": "run_doe_matrix",
            "description": "Runs a parallel Multi-Scenario Design-of-Experiments (DOE) comparison matrix (MaterialVsAirflow, TimSensitivity, PowerLoadSweep, or AmbientMarginSweep), flags Pareto-optimal designs, and optionally exports CSV & HTML trade-off reports.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset": {
                        "type": "string",
                        "enum": ["CpuFinnedHeatsink", "BatteryPackCooling", "InsulatedSteamPipe", "MultiChipPcb"],
                        "default": "CpuFinnedHeatsink"
                    },
                    "template": {
                        "type": "string",
                        "enum": ["MaterialVsAirflow", "TimSensitivity", "PowerLoadSweep", "AmbientMarginSweep"],
                        "default": "MaterialVsAirflow"
                    },
                    "grid_resolution": { "type": "integer", "minimum": 16, "maximum": 44, "default": 22 },
                    "csv_path": { "type": "string", "description": "Optional output path for DOE comparison CSV" },
                    "html_path": { "type": "string", "description": "Optional output path for DOE SVG HTML report" }
                }
            }
        },
        {
            "name": "jedec_thermal_report",
            "description": "Extracts IEC 60747-15 / JEDEC JESD51 semiconductor thermal metrics (theta_JA, theta_JC_top, theta_JB, Psi_JT, Psi_JB, P_max, AEC-Q100 grade, and thermal derating curve P_max(T_A)) and optionally exports a compliance CSV.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset": {
                        "type": "string",
                        "enum": ["CpuFinnedHeatsink", "BatteryPackCooling", "MultiChipPcb"],
                        "default": "CpuFinnedHeatsink"
                    },
                    "heat_power_w": { "type": "number", "description": "Optional die power override [W]" },
                    "t_ambient_c": { "type": "number", "description": "Optional ambient temperature override [°C]" },
                    "enable_cfd": { "type": "boolean", "default": false },
                    "cfd_velocity_m_s": { "type": "number", "default": 2.8 },
                    "grid_resolution": { "type": "integer", "minimum": 16, "maximum": 64, "default": 32 },
                    "csv_path": { "type": "string", "description": "Optional output path for JEDEC compliance CSV" }
                }
            },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "extract_rc_thermal_network",
            "description": "Extracts a multi-stage Foster & Cauer dynamic RC thermal network from a 3D transient heating response and generates an LTspice/PSpice/ngspice compatible .subckt SPICE netlist.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset": {
                        "type": "string",
                        "enum": ["CpuFinnedHeatsink", "BatteryPackCooling", "MultiChipPcb"],
                        "default": "CpuFinnedHeatsink"
                    },
                    "n_stages": { "type": "integer", "minimum": 2, "maximum": 5, "default": 4 },
                    "spice_path": { "type": "string", "description": "Optional output path to save the .subckt SPICE netlist" }
                }
            },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "calibrate_thermal_model",
            "description": "Inverse-calibrates convection coefficient h [W/(m^2·K)] and TIM interfacial contact resistance R''_c [m^2·K/W] to minimize RMSE against experimental thermocouple measurements.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset": {
                        "type": "string",
                        "enum": ["CpuFinnedHeatsink", "BatteryPackCooling", "MultiChipPcb"],
                        "default": "CpuFinnedHeatsink"
                    },
                    "measured_probes": {
                        "type": "array",
                        "description": "Experimental readings: [{name:'TC1', pos_mm:[0,0,1.2], measured_t_c:78.5}]",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": { "type": "string" },
                                "pos_mm": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                                "measured_t_c": { "type": "number" }
                            },
                            "required": ["pos_mm", "measured_t_c"]
                        }
                    },
                    "grid_resolution": { "type": "integer", "minimum": 16, "maximum": 32, "default": 20 }
                },
                "required": ["measured_probes"]
            }
        },
        {
            "name": "solve_fan_and_flow_network",
            "description": "Matches a fan P-Q curve against a 3D heatsink's channel CFD hydraulic impedance to find the exact operating point (CFM, m/s, Pa), and solves a 1D parallel cooling manifold branch network (Darcy-Weisbach flow distribution & maldistribution %).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset": {
                        "type": "string",
                        "enum": ["CpuFinnedHeatsink", "BatteryPackCooling", "MultiChipPcb"],
                        "default": "CpuFinnedHeatsink"
                    },
                    "fan_preset": {
                        "type": "string",
                        "enum": ["Compact40mm", "Server80mmHighStatic", "Desktop120mmQuiet", "IndustrialBlower"],
                        "default": "Server80mmHighStatic"
                    },
                    "manifold_mass_flow_kg_s": { "type": "number", "default": 0.08 }
                }
            },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "run_vv_benchmarks",
            "description": "Runs KThermo's 4 canonical NAFEMS / closed-form analytical heat-transfer Verification & Validation (V&V) benchmarks (Biot slab, volumetric Poisson, NAFEMS T1 hollow cylinder, transient lumped capacitance) and optionally exports an HTML QA certificate.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "html_path": { "type": "string", "description": "Optional output path for HTML V&V QA certificate" }
                }
            },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "check_updates",
            "description": "Checks GitHub Releases for a newer version of KThermo, returning current version, latest release metadata, platform package asset URL/size, and whether an update is available.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "include_prereleases": { "type": "boolean", "default": false, "description": "Include pre-release / beta tags" }
                }
            },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "run_cfd_3d_navier_stokes",
            "description": "Runs the true 3D Incompressible Navier-Stokes Chorin Projection solver with Boussinesq natural-convection buoyancy, 3D Pressure Poisson SSOR-PCG (div u = 0), fluid energy transport, and RK2 streamlines.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset": { "type": "string", "default": "CpuFinnedHeatsink" },
                    "inlet_velocity_m_s": { "type": "number", "default": 1.8, "description": "0.0 for pure buoyancy-driven natural convection" },
                    "enable_buoyancy": { "type": "boolean", "default": true },
                    "axis": { "type": "string", "enum": ["PosX", "NegX", "PosY", "NegY"], "default": "PosY" },
                    "grid_resolution": { "type": "integer", "default": 24 }
                }
            },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "run_s2s_radiation",
            "description": "Computes Surface-to-Surface (S2S) ray-occluded view factors F_ij and solves the Gray-Diffuse Enclosure Radiosity linear system for a 3D thermal scene, plus optional PCB orthotropic k, busbar Joule heating, and JEDEC DELPHI CTM.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset": { "type": "string", "default": "MultiChipPcb" },
                    "grid_resolution": { "type": "integer", "default": 24 },
                    "include_industry_extras": { "type": "boolean", "default": true }
                }
            },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "run_battery_thermal_runaway",
            "description": "Simulates EV/ESS Li-Ion multi-cell thermal runaway Arrhenius propagation (UL 9540A / GB 38031) across stacked cells separated by thermal barrier pads (aerogel/mica/silicone) to check whether propagation is arrested.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "n_cells": { "type": "integer", "minimum": 3, "maximum": 10, "default": 5 },
                    "barrier_thickness_mm": { "type": "number", "default": 2.0 },
                    "barrier_k_w_m_k": { "type": "number", "default": 0.024 },
                    "cooling_g_w_k": { "type": "number", "default": 1.8 }
                }
            },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "run_pareto_optimization",
            "description": "Runs NSGA-II multi-objective genetic optimization over finned heatsink design variables (fin count, height, thickness, air velocity) to discover the non-dominated Pareto frontier minimizing peak temperature, metal mass, and fan pressure drop.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "heat_load_w": { "type": "number", "default": 75.0 },
                    "max_temp_limit_c": { "type": "number", "default": 80.0 },
                    "population_size": { "type": "integer", "default": 48 },
                    "generations": { "type": "integer", "default": 28 }
                }
            },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "run_monte_carlo_uq",
            "description": "Performs Monte Carlo Uncertainty Quantification (3-sigma bounds, P50/P95/P99, Cpk, Pass Probability %) and +/-2-sigma Tornado sensitivity ranking across power, TIM resistance, airflow, conductivity, and ambient temperature tolerances.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "nominal_power_w": { "type": "number", "default": 65.0 },
                    "nominal_r_theta_k_w": { "type": "number", "default": 0.62 },
                    "nominal_r_tim_k_w": { "type": "number", "default": 0.14 },
                    "target_max_temp_c": { "type": "number", "default": 85.0 },
                    "n_samples": { "type": "integer", "default": 1000 }
                }
            },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "run_topology_optimization",
            "description": "Runs 3D SIMP (Solid Isotropic Material with Penalization, p=3) thermal compliance topology optimization with cone sensitivity filter and OC bisection, returning compliance reduction, peak temperature, and extracted 3D organic mesh stats.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "volume_fraction": { "type": "number", "default": 0.35 },
                    "heat_load_w": { "type": "number", "default": 80.0 },
                    "k_solid_w_m_k": { "type": "number", "default": 200.0 },
                    "nx": { "type": "integer", "default": 12 },
                    "ny": { "type": "integer", "default": 12 },
                    "nz": { "type": "integer", "default": 6 }
                }
            },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "export_cae_artifacts",
            "description": "Exports commercial CAE interoperability artifacts for a 3D thermal scene: ParaView Legacy VTK 3D volume (.vtk), FMI 2.0 Co-Simulation FMU (modelDescription.xml + C source), and/or Pure-Rust native Engineering Approval PDF report (.pdf).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset": { "type": "string", "default": "CpuFinnedHeatsink" },
                    "grid_resolution": { "type": "integer", "default": 24 },
                    "vtk_path": { "type": "string", "description": "Optional output path for ParaView .vtk volume file" },
                    "fmu_dir": { "type": "string", "description": "Optional output directory for FMI 2.0 modelDescription.xml & C FMU source" },
                    "pdf_path": { "type": "string", "description": "Optional output path for native PDF 1.4 approval report" },
                    "doc_number": { "type": "string", "default": "KT-2026-001" },
                    "engineer_name": { "type": "string", "default": "Thermal Lead" }
                }
            }
        }
    ])
}

fn prompts() -> Value {
    json!([
        {
            "name": "kreate_thermal_loop",
            "description": "Closed-loop thermal co-design between Kreate 3D CAD and KThermo FEA solver",
            "arguments": [
                { "name": "max_temp_c", "description": "Target maximum allowable temperature in °C (e.g. 75)", "required": true }
            ]
        },
        {
            "name": "power_cycle_audit",
            "description": "1st-law and 2nd-law exergy destruction audit of a thermodynamic cycle",
            "arguments": [
                { "name": "cycle", "description": "Cycle type (Rankine, Brayton, CombinedCycle, SupercriticalCo2, OrganicRankine, VaporCompression, Otto, Diesel, Stirling)", "required": true }
            ]
        }
    ])
}

fn resources() -> Value {
    json!([
        {
            "uri": "kthermo://catalog/fluids",
            "name": "KThermo Real-Fluid EOS Catalog",
            "mimeType": "application/json",
            "description": "Critical constants and operating temperature ranges for all 10 working fluids"
        },
        {
            "uri": "kthermo://catalog/materials",
            "name": "KThermo Engineering Solid Materials",
            "mimeType": "application/json",
            "description": "Thermal conductivity k(T), specific heat, density, emissivity, CTE, and max service temperature"
        }
    ])
}

/// Handles a single JSON-RPC 2.0 MCP message; returns `None` for notifications.
pub fn handle_mcp_message(msg: &Value) -> Option<Value> {
    let method = msg.get("method").and_then(Value::as_str)?;
    let id = msg.get("id").cloned();
    // Notifications have no `id`
    id.as_ref()?;
    let id = id.unwrap();
    let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));

    match method {
        "initialize" => {
            let asked = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .unwrap_or(PROTOCOL_VERSION);
            let version = if KNOWN_VERSIONS.contains(&asked) {
                asked
            } else {
                PROTOCOL_VERSION
            };
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": version,
                    "capabilities": {
                        "tools": {},
                        "prompts": {},
                        "resources": {}
                    },
                    "serverInfo": {
                        "name": "kthermo",
                        "version": env!("CARGO_PKG_VERSION")
                    },
                    "instructions": INSTRUCTIONS
                }
            }))
        }
        "ping" => Some(json!({ "jsonrpc": "2.0", "id": id, "result": {} })),
        "tools/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": { "tools": tools() }
        })),
        "prompts/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": { "prompts": prompts() }
        })),
        "prompts/get" => {
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            let prompt_text = match name {
                "kreate_thermal_loop" => {
                    let limit = args
                        .get("max_temp_c")
                        .and_then(Value::as_str)
                        .unwrap_or("75");
                    format!(
                        "Run `pull_kreate_and_solve` to fetch the active 3D model from Kreate and solve its 3D temperature field. \
                         If peak temperature exceeds {limit} °C, run `optimize_heatsink` and `push_heatsink_to_kreate` (or adjust Kreate geometry via kreate-mcp), \
                         then verify again until T_max <= {limit} °C."
                    )
                }
                "power_cycle_audit" => {
                    let cyc = args
                        .get("cycle")
                        .and_then(Value::as_str)
                        .unwrap_or("Rankine");
                    format!(
                        "Call `solve_cycle` for `{cyc}` and report: (1) 1st-Law efficiency or COP, (2) 2nd-Law efficiency vs Carnot, \
                         (3) the component with the largest exergy destruction [W], and (4) actionable parameter improvements."
                    )
                }
                _ => {
                    return Some(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32602, "message": format!("unknown prompt: {name}") }
                    }));
                }
            };
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "messages": [{
                        "role": "user",
                        "content": { "type": "text", "text": prompt_text }
                    }]
                }
            }))
        }
        "resources/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": { "resources": resources() }
        })),
        "resources/read" => {
            let uri = params.get("uri").and_then(Value::as_str).unwrap_or("");
            let payload = match uri {
                "kthermo://catalog/fluids" => {
                    let list: Vec<Value> = FluidKind::ALL
                        .iter()
                        .map(|&f| {
                            let s = f.spec();
                            json!({
                                "code": f.code(),
                                "name_ko": f.label_ko(),
                                "name_en": f.label_en(),
                                "t_crit_k": s.t_crit_k,
                                "p_crit_pa": s.p_crit_pa,
                                "t_min_k": s.t_min_k,
                                "t_max_k": s.t_max_k
                            })
                        })
                        .collect();
                    json!(list)
                }
                "kthermo://catalog/materials" => {
                    let list: Vec<Value> = SolidMaterialId::PRESETS
                        .iter()
                        .map(|&m| serde_json::to_value(SolidMaterial::preset(m)).unwrap())
                        .collect();
                    json!(list)
                }
                _ => {
                    return Some(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32602, "message": format!("unknown resource: {uri}") }
                    }));
                }
            };
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "contents": [{
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": serde_json::to_string_pretty(&payload).unwrap_or_default()
                    }]
                }
            }))
        }
        "tools/call" => {
            let Some(name) = params.get("name").and_then(Value::as_str) else {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32602, "message": "missing tool name" }
                }));
            };
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            match dispatch_tool(name, &args) {
                Ok(content) => Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": content,
                        "isError": false
                    }
                })),
                Err(ProtocolOrToolErr::UnknownTool(t)) => Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32602, "message": format!("unknown tool: {t}") }
                })),
                Err(ProtocolOrToolErr::ToolFailed(why)) => Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": [{ "type": "text", "text": why }],
                        "isError": true
                    }
                })),
            }
        }
        other => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32601, "message": format!("method not found: {other}") }
        })),
    }
}

enum ProtocolOrToolErr {
    UnknownTool(String),
    ToolFailed(String),
}

fn dispatch_tool(name: &str, args: &Value) -> Result<Vec<Value>, ProtocolOrToolErr> {
    let text_ok = |val: Value| -> Result<Vec<Value>, ProtocolOrToolErr> {
        Ok(vec![json!({
            "type": "text",
            "text": serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string())
        })])
    };
    let fail = |e: String| Err(ProtocolOrToolErr::ToolFailed(e));

    match name {
        "fluid_state" => {
            let f_str = args.get("fluid").and_then(Value::as_str).unwrap_or("Water");
            let Some(fluid) = FluidKind::from_name(f_str) else {
                return fail(format!("지원하지 않는 유체입니다: {f_str}"));
            };
            let pair = args
                .get("pair")
                .and_then(Value::as_str)
                .unwrap_or("PT")
                .to_ascii_uppercase();
            let p = args
                .get("p_pa")
                .and_then(Value::as_f64)
                .unwrap_or(101_325.0);
            let t = args.get("t_k").and_then(Value::as_f64).unwrap_or(298.15);
            let st = match pair.as_str() {
                "PT" => state_pt(fluid, p, t),
                "PH" => {
                    let h = args
                        .get("h_j_kg")
                        .and_then(Value::as_f64)
                        .ok_or_else(|| ProtocolOrToolErr::ToolFailed("h_j_kg 필수".into()))?;
                    state_ph(fluid, p, h)
                }
                "PS" => {
                    let s = args
                        .get("s_j_kg_k")
                        .and_then(Value::as_f64)
                        .ok_or_else(|| ProtocolOrToolErr::ToolFailed("s_j_kg_k 필수".into()))?;
                    state_ps(fluid, p, s)
                }
                "PX" => {
                    let x = args
                        .get("quality")
                        .and_then(Value::as_f64)
                        .ok_or_else(|| ProtocolOrToolErr::ToolFailed("quality 필수".into()))?;
                    state_px(fluid, p, x)
                }
                "TX" => {
                    let x = args
                        .get("quality")
                        .and_then(Value::as_f64)
                        .ok_or_else(|| ProtocolOrToolErr::ToolFailed("quality 필수".into()))?;
                    state_tx(fluid, t, x)
                }
                other => return fail(format!("알 수 없는 상태량 조합: {other}")),
            }
            .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;

            text_ok(json!({
                "fluid": fluid.code(),
                "phase": st.phase.label_en(),
                "phase_ko": st.phase.label_ko(),
                "t_k": st.t_k,
                "t_celsius": st.t_celsius(),
                "p_pa": st.p_pa,
                "p_bar": st.p_bar(),
                "rho_kg_m3": st.rho_kg_m3,
                "v_m3_kg": st.v_m3_kg,
                "h_kj_kg": st.h_j_kg * 1e-3,
                "s_kj_kg_k": st.s_j_kg_k * 1e-3,
                "u_kj_kg": st.u_j_kg * 1e-3,
                "exergy_kj_kg": st.exergy_j_kg * 1e-3,
                "cp_j_kg_k": st.cp_j_kg_k,
                "cv_j_kg_k": st.cv_j_kg_k,
                "quality": st.quality,
                "z_factor": st.z_factor,
                "sound_speed_m_s": st.sound_speed_m_s,
                "mu_pa_s": st.mu_pa_s,
                "k_w_m_k": st.k_w_m_k,
                "prandtl": st.prandtl
            }))
        }
        "estimate_convection" => {
            let fluid = args
                .get("fluid")
                .and_then(Value::as_str)
                .and_then(FluidKind::from_name)
                .unwrap_or(FluidKind::Air);
            let p = args
                .get("p_pa")
                .and_then(Value::as_f64)
                .unwrap_or(101_325.0);
            let tb = args
                .get("t_bulk_k")
                .and_then(Value::as_f64)
                .unwrap_or(298.15);
            let ts = args
                .get("t_surface_k")
                .and_then(Value::as_f64)
                .unwrap_or(343.15);
            let vel = args
                .get("velocity_m_s")
                .and_then(Value::as_f64)
                .unwrap_or(2.5);
            let len = args
                .get("char_length_m")
                .and_then(Value::as_f64)
                .unwrap_or(0.08);
            let pipe = args
                .get("internal_pipe")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let est = estimate_convection_h(fluid, p, tb, ts, vel, len, pipe);
            text_ok(serde_json::to_value(est).unwrap())
        }
        "solve_cycle" => {
            let kind_str = args
                .get("kind")
                .and_then(Value::as_str)
                .unwrap_or("Rankine");
            let kind = match kind_str.to_ascii_lowercase().as_str() {
                "rankine" => CycleKind::Rankine,
                "brayton" => CycleKind::Brayton,
                "turbojet" | "jet" | "jetengine" => CycleKind::Turbojet,
                "combinedcycle" | "ccgt" | "combined" => CycleKind::CombinedCycle,
                "supercriticalco2" | "sco2" => CycleKind::SupercriticalCo2,
                "organicrankine" | "orc" => CycleKind::OrganicRankine,
                "vaporcompression" | "vcc" | "heatpump" => CycleKind::VaporCompression,
                "otto" => CycleKind::Otto,
                "diesel" => CycleKind::Diesel,
                "stirling" => CycleKind::Stirling,
                _ => return fail(format!("지원하지 않는 사이클 종류: {kind_str}")),
            };
            let mut cfg = CycleConfig::preset(kind);
            if let Some(fl) = args
                .get("fluid")
                .and_then(Value::as_str)
                .and_then(FluidKind::from_name)
            {
                cfg.fluid = fl;
            }
            if let Some(v) = args.get("mass_flow_kg_s").and_then(Value::as_f64) {
                cfg.mass_flow_kg_s = v;
            }
            if let Some(v) = args.get("p_high_pa").and_then(Value::as_f64) {
                cfg.p_high_pa = v;
            }
            if let Some(v) = args.get("p_low_pa").and_then(Value::as_f64) {
                cfg.p_low_pa = v;
            }
            if let Some(v) = args.get("t_high_k").and_then(Value::as_f64) {
                cfg.t_high_k = v;
            }
            if let Some(v) = args.get("t_low_k").and_then(Value::as_f64) {
                cfg.t_low_k = v;
            }
            if let Some(v) = args.get("eta_turbine").and_then(Value::as_f64) {
                cfg.eta_turbine = v;
            }
            if let Some(v) = args.get("eta_compressor").and_then(Value::as_f64) {
                cfg.eta_compressor = v;
            }
            if let Some(v) = args
                .get("regenerator_effectiveness")
                .and_then(Value::as_f64)
            {
                cfg.regenerator_effectiveness = v;
            }
            if let Some(v) = args.get("enable_reheat").and_then(Value::as_bool) {
                cfg.enable_reheat = v;
            }
            if let Some(v) = args.get("superheat_k").and_then(Value::as_f64) {
                cfg.superheat_k = v;
            }
            if let Some(v) = args.get("subcooling_k").and_then(Value::as_f64) {
                cfg.subcooling_k = v;
            }
            if let Some(v) = args.get("compression_ratio").and_then(Value::as_f64) {
                cfg.compression_ratio = v;
            }
            if let Some(v) = args.get("cutoff_ratio").and_then(Value::as_f64) {
                cfg.cutoff_ratio = v;
            }
            if let Some(v) = args.get("flight_mach").and_then(Value::as_f64) {
                cfg.flight_mach = v;
            }

            let res =
                solve_cycle(&cfg).map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            let _ = try_call_live_kthermo_gui(
                "set_cycle",
                &serde_json::to_value(&cfg).unwrap_or(Value::Null),
            );

            let states_out: Vec<Value> = res
                .states
                .iter()
                .map(|s| {
                    json!({
                        "index": s.index,
                        "name_ko": s.name_ko,
                        "name_en": s.name_en,
                        "t_celsius": s.state.t_celsius(),
                        "t_k": s.state.t_k,
                        "p_kpa": s.state.p_kpa(),
                        "h_kj_kg": s.state.h_j_kg * 1e-3,
                        "s_kj_kg_k": s.state.s_j_kg_k * 1e-3,
                        "quality": s.state.quality,
                        "phase": s.state.phase.label_en()
                    })
                })
                .collect();

            text_ok(json!({
                "cycle": format!("{:?}", res.config.kind),
                "fluid": res.config.fluid.code(),
                "net_power_kw": res.net_power_w * 1e-3,
                "q_in_kw": res.q_in_w * 1e-3,
                "q_out_kw": res.q_out_w * 1e-3,
                "thermal_efficiency": res.thermal_efficiency,
                "carnot_efficiency": res.carnot_efficiency,
                "second_law_efficiency": res.second_law_efficiency,
                "cop_cooling": res.cop_cooling,
                "cop_heating": res.cop_heating,
                "back_work_ratio": res.back_work_ratio,
                "total_exergy_destruction_kw": res.total_exergy_destruction_w * 1e-3,
                "propulsion": res.propulsion,
                "components": res.components,
                "states": states_out,
                "summary_ko": res.summary_ko,
                "summary_en": res.summary_en
            }))
        }
        "parametric_cycle_sweep" => {
            let kind_str = args
                .get("kind")
                .and_then(Value::as_str)
                .unwrap_or("CombinedCycle");
            let kind = match kind_str.to_ascii_lowercase().as_str() {
                "rankine" => CycleKind::Rankine,
                "brayton" => CycleKind::Brayton,
                "turbojet" | "jet" | "jetengine" => CycleKind::Turbojet,
                "combinedcycle" | "ccgt" | "combined" => CycleKind::CombinedCycle,
                "supercriticalco2" | "sco2" => CycleKind::SupercriticalCo2,
                "organicrankine" | "orc" => CycleKind::OrganicRankine,
                "vaporcompression" | "vcc" | "heatpump" => CycleKind::VaporCompression,
                "otto" => CycleKind::Otto,
                "diesel" => CycleKind::Diesel,
                "stirling" => CycleKind::Stirling,
                _ => return fail(format!("지원하지 않는 사이클 종류: {kind_str}")),
            };
            let param = match args
                .get("param")
                .and_then(Value::as_str)
                .unwrap_or("PressureRatio")
            {
                "PeakTemperature" => CycleSweepParam::PeakTemperature,
                "TurbineEfficiency" => CycleSweepParam::TurbineEfficiency,
                "RegeneratorEffectiveness" => CycleSweepParam::RegeneratorEffectiveness,
                _ => CycleSweepParam::PressureRatio,
            };
            let n_steps = args
                .get("n_steps")
                .and_then(Value::as_u64)
                .unwrap_or(11)
                .clamp(3, 31) as usize;
            let cfg = CycleConfig::preset(kind);
            let sweep = sweep_cycle_parameter(&cfg, param, n_steps);
            text_ok(serde_json::to_value(sweep).unwrap())
        }
        "psychrometric_state" => {
            let t_db_c = args.get("t_db_c").and_then(Value::as_f64).unwrap_or(32.0);
            let p_tot = args
                .get("p_total_pa")
                .and_then(Value::as_f64)
                .unwrap_or(101_325.0);
            let st = if let Some(w_g) = args.get("w_g_kg").and_then(Value::as_f64) {
                psychro_from_tdb_w(t_db_c + 273.15, w_g * 1e-3, p_tot)
            } else if let Some(twb_c) = args.get("t_wb_c").and_then(Value::as_f64) {
                psychro_from_tdb_twb(t_db_c + 273.15, twb_c + 273.15, p_tot)
            } else {
                let rh_pct = args.get("rh_pct").and_then(Value::as_f64).unwrap_or(60.0);
                psychro_from_tdb_rh(t_db_c + 273.15, rh_pct * 0.01, p_tot)
            };

            let coil_json = args
                .get("coil_surface_t_c")
                .and_then(Value::as_f64)
                .map(|tc| {
                    let bf = args
                        .get("coil_bypass_factor")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.15);
                    let flow = args
                        .get("air_flow_m3_s")
                        .and_then(Value::as_f64)
                        .unwrap_or(1.0);
                    let coil = solve_hvac_coil(&st, tc + 273.15, bf, flow);
                    json!({
                        "outlet_t_db_c": coil.outlet.t_db_c(),
                        "outlet_rh_pct": coil.outlet.rh * 100.0,
                        "outlet_w_g_kg": coil.outlet.w_g_per_kg(),
                        "outlet_in_ashrae55_comfort": coil.outlet.in_ashrae55_comfort,
                        "q_total_kw": coil.q_total_w * 1e-3,
                        "q_sensible_kw": coil.q_sensible_w * 1e-3,
                        "q_latent_kw": coil.q_latent_w * 1e-3,
                        "sensible_heat_ratio": coil.sensible_heat_ratio,
                        "condensate_kg_h": coil.condensate_kg_h
                    })
                });

            let mixed_json = args.get("mix_t_db_c").and_then(Value::as_f64).map(|mt| {
                let mrh = args
                    .get("mix_rh_pct")
                    .and_then(Value::as_f64)
                    .unwrap_or(50.0);
                let frac2 = args
                    .get("mix_ratio_stream2")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.25)
                    .clamp(0.0, 1.0);
                let st2 = psychro_from_tdb_rh(mt + 273.15, mrh * 0.01, p_tot);
                let mix = solve_hvac_adiabatic_mixing(&st, 1.0 - frac2, &st2, frac2);
                json!({
                    "t_db_c": mix.t_db_c(),
                    "rh_pct": mix.rh * 100.0,
                    "t_wb_c": mix.t_wb_c(),
                    "t_dp_c": mix.t_dp_c(),
                    "w_g_kg": mix.w_g_per_kg(),
                    "h_kj_kg": mix.h_kj_per_kg(),
                    "in_ashrae55_comfort": mix.in_ashrae55_comfort
                })
            });

            text_ok(json!({
                "t_db_c": st.t_db_c(),
                "rh_pct": st.rh * 100.0,
                "t_wb_c": st.t_wb_c(),
                "t_dp_c": st.t_dp_c(),
                "w_g_kg": st.w_g_per_kg(),
                "h_kj_kg_da": st.h_kj_per_kg(),
                "specific_volume_m3_kg_da": st.specific_volume_m3_kg_da,
                "density_kg_m3": st.density_kg_m3,
                "in_ashrae55_comfort": st.in_ashrae55_comfort,
                "coil": coil_json,
                "adiabatic_mix": mixed_json
            }))
        }
        "design_heat_exchanger" => {
            let mut spec = HeatExchangerSpec::default();
            if let Some(arr) = args.get("arrangement").and_then(Value::as_str) {
                spec.arrangement = match arr {
                    "ParallelFlow" => HxFlowArrangement::ParallelFlow,
                    "ShellAndTube1_2" => HxFlowArrangement::ShellAndTube1_2,
                    "CrossFlowUnmixed" => HxFlowArrangement::CrossFlowUnmixed,
                    _ => HxFlowArrangement::CounterFlow,
                };
            }
            if let Some(v) = args.get("t_hot_in_k").and_then(Value::as_f64) {
                spec.t_hot_in_k = v;
            }
            if let Some(v) = args.get("m_dot_hot_kg_s").and_then(Value::as_f64) {
                spec.m_dot_hot_kg_s = v;
            }
            if let Some(v) = args.get("cp_hot_j_kg_k").and_then(Value::as_f64) {
                spec.cp_hot_j_kg_k = v;
            }
            if let Some(v) = args.get("t_cold_in_k").and_then(Value::as_f64) {
                spec.t_cold_in_k = v;
            }
            if let Some(v) = args.get("m_dot_cold_kg_s").and_then(Value::as_f64) {
                spec.m_dot_cold_kg_s = v;
            }
            if let Some(v) = args.get("cp_cold_j_kg_k").and_then(Value::as_f64) {
                spec.cp_cold_j_kg_k = v;
            }
            if let Some(v) = args.get("u_overall_w_m2_k").and_then(Value::as_f64) {
                spec.u_overall_w_m2_k = v;
            }
            if let Some(v) = args.get("area_m2").and_then(Value::as_f64) {
                spec.area_m2 = v;
            }
            let res = solve_heat_exchanger(&spec);
            text_ok(serde_json::to_value(res).unwrap())
        }
        "optimize_heatsink" => {
            let mut hp = HeatsinkParams::default();
            if let Some(v) = args.get("base_width_m").and_then(Value::as_f64) {
                hp.base_width_m = v;
            }
            if let Some(v) = args.get("base_length_m").and_then(Value::as_f64) {
                hp.base_length_m = v;
            }
            if let Some(v) = args.get("base_thickness_m").and_then(Value::as_f64) {
                hp.base_thickness_m = v;
            }
            if let Some(v) = args.get("fin_height_m").and_then(Value::as_f64) {
                hp.fin_height_m = v;
            }
            if let Some(m) = args
                .get("material")
                .and_then(Value::as_str)
                .and_then(SolidMaterialId::from_name)
            {
                hp.material = m;
            }
            if let Some(v) = args.get("heat_load_w").and_then(Value::as_f64) {
                hp.heat_load_w = v;
            }
            if let Some(v) = args.get("t_ambient_k").and_then(Value::as_f64) {
                hp.t_ambient_k = v;
            }
            if let Some(v) = args.get("air_velocity_m_s").and_then(Value::as_f64) {
                hp.air_velocity_m_s = v;
            }

            let initial = evaluate_heatsink(&hp);
            let (opt_params, opt_rating) = optimize_heatsink(&hp);
            text_ok(json!({
                "initial_rating": initial,
                "optimized_params": opt_params,
                "optimized_rating": opt_rating
            }))
        }
        "optimize_3d_heatsink_loop" => {
            let mut hp = HeatsinkParams::default();
            if let Some(v) = args.get("heat_load_w").and_then(Value::as_f64) {
                hp.heat_load_w = v;
            }
            if let Some(v) = args.get("air_velocity_m_s").and_then(Value::as_f64) {
                hp.air_velocity_m_s = v;
            }
            if let Some(m) = args
                .get("material")
                .and_then(Value::as_str)
                .and_then(SolidMaterialId::from_name)
            {
                hp.material = m;
            }
            let target_t_k = args
                .get("target_max_temp_c")
                .and_then(Value::as_f64)
                .unwrap_or(75.0)
                + 273.15;
            let max_dp = args.get("max_pressure_drop_pa").and_then(Value::as_f64);
            let enable_cfd = args
                .get("enable_cfd")
                .and_then(Value::as_bool)
                .unwrap_or(true);

            let opt = closed_loop_heatsink_optimize(&hp, target_t_k, max_dp, enable_cfd)
                .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;

            let _ = try_call_live_kthermo_gui(
                "set_scene_3d",
                &serde_json::to_value(&opt.best_scene).unwrap_or(Value::Null),
            );
            let pushed_kreate = if args
                .get("push_to_kreate")
                .and_then(Value::as_bool)
                .unwrap_or(true)
            {
                discover_kreate()
                    .and_then(|ep| push_heatsink_to_kreate(&ep, &opt.best_params).ok())
                    .is_some()
            } else {
                false
            };

            text_ok(json!({
                "target_met": opt.target_met,
                "best_params": opt.best_params,
                "best_t_max_celsius": opt.best_solution.t_max_k - 273.15,
                "best_r_theta_ja_k_w": opt.best_solution.r_theta_ja_k_w,
                "best_pressure_drop_pa": opt.best_solution.cfd_result.as_ref().map(|c| c.pressure_drop_pa),
                "iterations_evaluated": opt.iterations.len(),
                "iterations": opt.iterations,
                "pushed_to_kreate": pushed_kreate,
                "diagnosis_ko": opt.best_solution.diagnosis_ko
            }))
        }
        "solve_3d_thermal" => {
            let mut scene = if let Some(path_str) = args.get("mesh_path").and_then(Value::as_str) {
                let cad_unit = match args
                    .get("cad_unit")
                    .and_then(Value::as_str)
                    .unwrap_or("AutoDetect")
                {
                    "mm" | "Millimeters" => CadLengthUnit::Millimeters,
                    "m" | "Meters" => CadLengthUnit::Meters,
                    "in" | "inch" | "Inches" => CadLengthUnit::Inches,
                    _ => CadLengthUnit::AutoDetect,
                };
                let asm = import_cad_assembly_with_unit(Path::new(path_str), cad_unit)
                    .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
                let default_mat = args
                    .get("material")
                    .and_then(Value::as_str)
                    .and_then(SolidMaterialId::from_name)
                    .unwrap_or(SolidMaterialId::Aluminum6063);
                let q = args
                    .get("heat_power_w")
                    .and_then(Value::as_f64)
                    .unwrap_or(45.0);
                let mut bodies: Vec<BodyPart> = asm
                    .solids
                    .into_iter()
                    .enumerate()
                    .map(|(idx, s)| {
                        let mat = if idx == 0 {
                            default_mat
                        } else {
                            infer_material_from_name(&s.name).unwrap_or(default_mat)
                        };
                        BodyPart {
                            name: s.name,
                            material: mat,
                            mesh: s.mesh,
                            shape: VolumeShape::CustomMesh,
                            heat_power_w: if idx == 0 { q } else { 0.0 },
                            fixed_temperature_k: None,
                            custom_material: None,
                            load_profile: HeatLoadProfile::Constant,
                        }
                    })
                    .collect();
                if bodies.is_empty() {
                    return fail("CAD 파일에 유효한 솔리드가 없습니다".into());
                }
                if bodies.iter().all(|b| b.heat_power_w <= 0.0) {
                    bodies[0].heat_power_w = q;
                }
                ThermalScene3D {
                    title: path_str.to_string(),
                    bodies,
                    ..ThermalScene3D::default()
                }
            } else {
                let preset = match args
                    .get("preset")
                    .and_then(Value::as_str)
                    .unwrap_or("CpuFinnedHeatsink")
                {
                    "BatteryPackCooling" => ThermalPreset3D::BatteryPackCooling,
                    "InsulatedSteamPipe" => ThermalPreset3D::InsulatedSteamPipe,
                    "MultiChipPcb" => ThermalPreset3D::MultiChipPcb,
                    "JetEngineTurbineBlade" | "JetTurbine" | "TurbineBlade" | "jet" => {
                        ThermalPreset3D::JetEngineTurbineBlade
                    }
                    "SealedChargerAdapter" | "charger" | "adapter" => {
                        ThermalPreset3D::SealedChargerAdapter
                    }
                    "HighPowerLedLamp" | "led" | "lamp" => ThermalPreset3D::HighPowerLedLamp,
                    "LaptopHeatpipeCooler" | "laptop" | "heatpipe" => {
                        ThermalPreset3D::LaptopHeatpipeCooler
                    }
                    "MotorDriverEnclosure" | "motor" | "enclosure" => {
                        ThermalPreset3D::MotorDriverEnclosure
                    }
                    _ => ThermalPreset3D::CpuFinnedHeatsink,
                };
                ThermalScene3D::from_preset(preset)
            };

            if let Some(q) = args.get("heat_power_w").and_then(Value::as_f64) {
                if let Some(first_src) = scene.bodies.iter_mut().find(|b| b.heat_power_w > 0.0) {
                    first_src.heat_power_w = q;
                } else if let Some(first) = scene.bodies.first_mut() {
                    first.heat_power_w = q;
                }
            }
            if let Some(v) = args.get("t_ambient_k").and_then(Value::as_f64) {
                scene.t_ambient_k = v;
            }
            if let Some(v) = args.get("h_conv_w_m2_k").and_then(Value::as_f64) {
                scene.h_conv_w_m2_k = v;
            }
            if let Some(v) = args.get("enable_radiation").and_then(Value::as_bool) {
                scene.enable_radiation = v;
            }
            if let Some(v) = args.get("grid_resolution").and_then(Value::as_u64) {
                scene.grid_resolution = v as usize;
            }
            if let Some(v) = args.get("transient_duration_s").and_then(Value::as_f64) {
                scene.transient_duration_s = v;
            }
            if let Some(v) = args.get("transient_dt_s").and_then(Value::as_f64) {
                scene.transient_dt_s = v;
            }
            if let Some(v) = args
                .get("contact_resistance_m2_k_w")
                .and_then(Value::as_f64)
            {
                scene.default_contact_resistance_m2_k_w = v.max(0.0);
            }
            if let Some(v) = args.get("enable_cfd").and_then(Value::as_bool) {
                scene.cfd.enabled = v;
                scene.cfd.t_inlet_k = scene.t_ambient_k;
            }
            if let Some(f) = args
                .get("cfd_fluid")
                .and_then(Value::as_str)
                .and_then(FluidKind::from_name)
            {
                scene.cfd.fluid = f;
            }
            if let Some(v) = args.get("cfd_velocity_m_s").and_then(Value::as_f64) {
                scene.cfd.inlet_velocity_m_s = v;
            }
            if let Some(ax) = args.get("cfd_axis").and_then(Value::as_str) {
                scene.cfd.axis = match ax {
                    "PosX" => CfdFlowAxis::PosX,
                    "NegX" => CfdFlowAxis::NegX,
                    "NegY" => CfdFlowAxis::NegY,
                    _ => CfdFlowAxis::PosY,
                };
            }
            if let Some(arr) = args.get("face_bcs").and_then(Value::as_array) {
                for item in arr {
                    let side = match item.get("side").and_then(Value::as_str).unwrap_or("PosZ") {
                        "NegX" => FaceSide::NegX,
                        "PosX" => FaceSide::PosX,
                        "NegY" => FaceSide::NegY,
                        "PosY" => FaceSide::PosY,
                        "NegZ" => FaceSide::NegZ,
                        _ => FaceSide::PosZ,
                    };
                    let val = item.get("value").and_then(Value::as_f64).unwrap_or(0.0);
                    let kind = match item
                        .get("kind")
                        .and_then(Value::as_str)
                        .unwrap_or("HeatFlux")
                    {
                        "FixedTemp" => FaceBoundaryKind::FixedTemp { t_k: val.max(50.0) },
                        "Convection" => FaceBoundaryKind::Convection {
                            h_w_m2_k: val.max(0.1),
                            t_amb_k: item
                                .get("t_amb_k")
                                .and_then(Value::as_f64)
                                .unwrap_or(scene.t_ambient_k),
                        },
                        "Adiabatic" => FaceBoundaryKind::Adiabatic,
                        _ => FaceBoundaryKind::HeatFlux { q_w_m2: val },
                    };
                    let body_name = item
                        .get("body_name")
                        .and_then(Value::as_str)
                        .map(str::to_string);
                    scene.face_bcs.push(FaceBoundaryPatch {
                        body_name,
                        side,
                        kind,
                    });
                }
            }

            let _ = try_call_live_kthermo_gui(
                "set_scene_3d",
                &serde_json::to_value(&scene).unwrap_or(Value::Null),
            );
            let sol = solve_thermal_3d(&scene)
                .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;

            text_ok(json!({
                "title": scene.title,
                "grid_dims": sol.dims,
                "t_min_celsius": sol.t_min_k - 273.15,
                "t_mean_celsius": sol.t_mean_k - 273.15,
                "t_max_celsius": sol.t_max_k - 273.15,
                "t_max_k": sol.t_max_k,
                "hotspot_pos_m": sol.hotspot_pos,
                "r_theta_ja_k_w": sol.r_theta_ja_k_w,
                "total_heat_in_w": sol.total_heat_in_w,
                "q_convection_out_w": sol.q_convection_out_w,
                "q_radiation_out_w": sol.q_radiation_out_w,
                "energy_balance_rel_err": sol.energy_balance_rel_err,
                "max_thermal_stress_mpa": sol.max_thermal_stress_mpa,
                "linear_iterations": sol.linear_iterations,
                "nonlinear_iterations": sol.nonlinear_iterations,
                "final_residual": sol.final_residual,
                "bodies": sol.body_summaries,
                "probe_readings": sol.probe_readings,
                "spec_audit": sol.spec_audit,
                "jedec_metrics": sol.jedec_metrics,
                "transient_frame_count": sol.transient_frames.len(),
                "cfd_result": sol.cfd_result.as_ref().map(|c| json!({
                    "fluid": c.fluid.label_en(),
                    "t_inlet_celsius": c.t_inlet_k - 273.15,
                    "t_outlet_celsius": c.t_outlet_k - 273.15,
                    "delta_t_fluid_k": c.delta_t_fluid_k,
                    "pressure_drop_pa": c.pressure_drop_pa,
                    "pumping_power_w": c.pumping_power_w,
                    "mean_h_w_m2_k": c.mean_h_w_m2_k,
                    "mean_reynolds": c.mean_reynolds,
                    "regime": c.regime_en
                })),
                "diagnosis_ko": sol.diagnosis_ko,
                "diagnosis_en": sol.diagnosis_en
            }))
        }
        "pull_kreate_and_solve" => {
            let Some(ep) = discover_kreate() else {
                return fail("실행 중인 Kreate 인스턴스(bridge.json)를 찾을 수 없습니다. Kreate를 먼저 실행해주세요.".into());
            };
            let only_sel = args
                .get("only_selected")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let mat = args
                .get("default_material")
                .and_then(Value::as_str)
                .and_then(SolidMaterialId::from_name)
                .unwrap_or(SolidMaterialId::Aluminum6063);
            let mut bodies = pull_bodies_from_kreate(&ep, only_sel, mat)
                .map_err(ProtocolOrToolErr::ToolFailed)?;
            let q = args
                .get("heat_power_w")
                .and_then(Value::as_f64)
                .unwrap_or(50.0);
            if bodies.iter().all(|b| b.heat_power_w == 0.0) {
                if let Some(first) = bodies.first_mut() {
                    first.heat_power_w = q;
                }
            }
            let detect_c = args
                .get("detect_contacts")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let tim_r = args
                .get("contact_resistance_m2_k_w")
                .and_then(Value::as_f64)
                .unwrap_or(2.5e-5);
            let contacts = if detect_c {
                detect_kreate_contacts(&ep, 0.001, only_sel).unwrap_or_default()
            } else {
                Vec::new()
            };
            let contact_interfaces = contacts_to_thermal_interfaces(&contacts, tim_r);
            let scene = ThermalScene3D {
                title: "Kreate Live Scene".into(),
                bodies,
                t_ambient_k: args
                    .get("t_ambient_k")
                    .and_then(Value::as_f64)
                    .unwrap_or(298.15),
                h_conv_w_m2_k: args
                    .get("h_conv_w_m2_k")
                    .and_then(Value::as_f64)
                    .unwrap_or(20.0),
                enable_radiation: true,
                insulate_bottom: false,
                grid_resolution: args
                    .get("grid_resolution")
                    .and_then(Value::as_u64)
                    .unwrap_or(36) as usize,
                transient_duration_s: 0.0,
                transient_dt_s: 2.0,
                initial_temperature_k: 298.15,
                contact_interfaces,
                ..ThermalScene3D::default()
            };
            let _ = try_call_live_kthermo_gui(
                "set_scene_3d",
                &serde_json::to_value(&scene).unwrap_or(Value::Null),
            );
            let sol = solve_thermal_3d(&scene)
                .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;

            let mut colored = false;
            if args
                .get("apply_colors_in_kreate")
                .and_then(Value::as_bool)
                .unwrap_or(true)
            {
                let pairs: Vec<(String, f64)> = sol
                    .body_summaries
                    .iter()
                    .map(|b| (b.name.clone(), b.t_max_k))
                    .collect();
                colored = push_thermal_colors_to_kreate(
                    &ep,
                    &pairs,
                    sol.t_min_k,
                    sol.t_max_k,
                    ColormapKind::Ironbow,
                )
                .is_ok();
            }

            text_ok(json!({
                "kreate_port": ep.port,
                "pulled_bodies": sol.body_summaries.len(),
                "detected_contacts": contacts,
                "colored_in_kreate": colored,
                "t_min_celsius": sol.t_min_k - 273.15,
                "t_max_celsius": sol.t_max_k - 273.15,
                "r_theta_ja_k_w": sol.r_theta_ja_k_w,
                "bodies": sol.body_summaries,
                "diagnosis_ko": sol.diagnosis_ko
            }))
        }
        "detect_kreate_thermal_contacts" => {
            let Some(ep) = discover_kreate() else {
                return fail("실행 중인 Kreate 인스턴스(bridge.json)를 찾을 수 없습니다.".into());
            };
            let tol = args
                .get("tolerance_m")
                .and_then(Value::as_f64)
                .unwrap_or(0.001);
            let sel = args
                .get("only_selected")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let contacts =
                detect_kreate_contacts(&ep, tol, sel).map_err(ProtocolOrToolErr::ToolFailed)?;
            let touching = contacts
                .iter()
                .filter(|c| c.contact_kind == "touching")
                .count();
            let crossing = contacts.len().saturating_sub(touching);
            text_ok(json!({
                "kreate_port": ep.port,
                "touching_count": touching,
                "crossing_count": crossing,
                "contacts": contacts
            }))
        }
        "push_heatsink_to_kreate" => {
            let Some(ep) = discover_kreate() else {
                return fail("실행 중인 Kreate 인스턴스(bridge.json)를 찾을 수 없습니다. Kreate를 먼저 실행해주세요.".into());
            };
            let mut hp = HeatsinkParams::default();
            if let Some(v) = args.get("base_width_m").and_then(Value::as_f64) {
                hp.base_width_m = v;
            }
            if let Some(v) = args.get("base_length_m").and_then(Value::as_f64) {
                hp.base_length_m = v;
            }
            if let Some(v) = args.get("base_thickness_m").and_then(Value::as_f64) {
                hp.base_thickness_m = v;
            }
            if let Some(v) = args.get("fin_height_m").and_then(Value::as_f64) {
                hp.fin_height_m = v;
            }
            if let Some(v) = args.get("fin_thickness_m").and_then(Value::as_f64) {
                hp.fin_thickness_m = v;
            }
            if let Some(v) = args.get("fin_count").and_then(Value::as_u64) {
                hp.fin_count = v as usize;
            }
            if let Some(m) = args
                .get("material")
                .and_then(Value::as_str)
                .and_then(SolidMaterialId::from_name)
            {
                hp.material = m;
            }
            if let Some(v) = args.get("heat_load_w").and_then(Value::as_f64) {
                hp.heat_load_w = v;
            }
            if let Some(v) = args.get("air_velocity_m_s").and_then(Value::as_f64) {
                hp.air_velocity_m_s = v;
            }

            let (final_hp, rating) = if args
                .get("optimize_fins")
                .and_then(Value::as_bool)
                .unwrap_or(true)
            {
                optimize_heatsink(&hp)
            } else {
                let r = evaluate_heatsink(&hp);
                (hp, r)
            };
            let reply =
                push_heatsink_to_kreate(&ep, &final_hp).map_err(ProtocolOrToolErr::ToolFailed)?;
            text_ok(json!({
                "kreate_port": ep.port,
                "heatsink": final_hp,
                "rating": rating,
                "kreate_reply": reply
            }))
        }
        "push_battery_coldplate_to_kreate" => {
            let mut spec = BatteryColdplateSpec::default();
            if let Some(v) = args.get("rows").and_then(Value::as_u64) {
                spec.rows = (v as usize).clamp(1, 6);
            }
            if let Some(v) = args.get("cols").and_then(Value::as_u64) {
                spec.cols = (v as usize).clamp(1, 6);
            }
            if let Some(v) = args.get("heat_per_cell_w").and_then(Value::as_f64) {
                spec.heat_per_cell_w = v.max(0.5);
            }
            if let Some(v) = args.get("hotspot_multiplier").and_then(Value::as_f64) {
                spec.hotspot_multiplier = v.clamp(1.0, 5.0);
            }
            if let Some(v) = args.get("coolant_temp_c").and_then(Value::as_f64) {
                spec.coolant_temp_k = v + 273.15;
            }
            let scene = ThermalScene3D::from_battery_coldplate(&spec);
            let _ = try_call_live_kthermo_gui(
                "set_scene_3d",
                &serde_json::to_value(&scene).unwrap_or(Value::Null),
            );
            let sol = solve_thermal_3d(&scene)
                .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            let push_flag = args
                .get("push_to_kreate")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let kreate_reply = if push_flag {
                discover_kreate().and_then(|ep| push_battery_coldplate_to_kreate(&ep, &spec).ok())
            } else {
                None
            };
            text_ok(json!({
                "battery_spec": spec,
                "pushed_to_kreate": kreate_reply.is_some(),
                "t_min_celsius": sol.t_min_k - 273.15,
                "t_max_celsius": sol.t_max_k - 273.15,
                "hotspot_pos_m": sol.hotspot_pos,
                "bodies": sol.body_summaries,
                "diagnosis_ko": sol.diagnosis_ko,
                "kreate_reply": kreate_reply
            }))
        }
        "push_heat_exchanger_to_kreate" => {
            let Some(ep) = discover_kreate() else {
                return fail("실행 중인 Kreate 인스턴스(bridge.json)를 찾을 수 없습니다.".into());
            };
            let mut spec = HeatExchangerSpec::default();
            if let Some(v) = args.get("t_hot_in_k").and_then(Value::as_f64) {
                spec.t_hot_in_k = v;
            }
            if let Some(v) = args.get("t_cold_in_k").and_then(Value::as_f64) {
                spec.t_cold_in_k = v;
            }
            if let Some(v) = args.get("u_overall_w_m2_k").and_then(Value::as_f64) {
                spec.u_overall_w_m2_k = v;
            }
            if let Some(v) = args.get("area_m2").and_then(Value::as_f64) {
                spec.area_m2 = v;
            }
            let res = solve_heat_exchanger(&spec);
            let reply = push_heat_exchanger_to_kreate(&ep, &spec, &res)
                .map_err(ProtocolOrToolErr::ToolFailed)?;
            text_ok(json!({
                "kreate_port": ep.port,
                "hx_result": res,
                "kreate_reply": reply
            }))
        }
        "push_thermal_overlay_to_kreate" => {
            let Some(ep) = discover_kreate() else {
                return fail("실행 중인 Kreate 인스턴스(bridge.json)를 찾을 수 없습니다.".into());
            };
            let preset = match args
                .get("preset")
                .and_then(Value::as_str)
                .unwrap_or("CpuFinnedHeatsink")
            {
                "BatteryPackCooling" => ThermalPreset3D::BatteryPackCooling,
                "InsulatedSteamPipe" => ThermalPreset3D::InsulatedSteamPipe,
                "MultiChipPcb" => ThermalPreset3D::MultiChipPcb,
                "JetEngineTurbineBlade" | "JetTurbine" | "TurbineBlade" | "jet" => {
                    ThermalPreset3D::JetEngineTurbineBlade
                }
                "SealedChargerAdapter" | "charger" | "adapter" => {
                    ThermalPreset3D::SealedChargerAdapter
                }
                "HighPowerLedLamp" | "led" | "lamp" => ThermalPreset3D::HighPowerLedLamp,
                "LaptopHeatpipeCooler" | "laptop" | "heatpipe" => {
                    ThermalPreset3D::LaptopHeatpipeCooler
                }
                "MotorDriverEnclosure" | "motor" | "enclosure" => {
                    ThermalPreset3D::MotorDriverEnclosure
                }
                _ => ThermalPreset3D::CpuFinnedHeatsink,
            };
            let cmap = match args
                .get("colormap")
                .and_then(Value::as_str)
                .unwrap_or("Ironbow")
            {
                "Turbo" => ColormapKind::Turbo,
                "Inferno" => ColormapKind::Inferno,
                "Viridis" => ColormapKind::Viridis,
                "Coolwarm" => ColormapKind::Coolwarm,
                _ => ColormapKind::Ironbow,
            };
            let scene = ThermalScene3D::from_preset(preset);
            let sol = solve_thermal_3d(&scene)
                .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            let (glb_path, imp) = push_thermal_glb_to_kreate(&ep, &sol, cmap)
                .map_err(ProtocolOrToolErr::ToolFailed)?;
            let pins = if args
                .get("include_hotspot_pins")
                .and_then(Value::as_bool)
                .unwrap_or(true)
            {
                Some(
                    push_hotspot_markers_to_kreate(&ep, &sol)
                        .map_err(ProtocolOrToolErr::ToolFailed)?,
                )
            } else {
                None
            };
            text_ok(json!({
                "kreate_port": ep.port,
                "imported_glb_path": glb_path,
                "t_min_celsius": sol.t_min_k - 273.15,
                "t_max_celsius": sol.t_max_k - 273.15,
                "hotspot_pos_m": sol.hotspot_pos,
                "import_reply": imp,
                "hotspot_pins_reply": pins
            }))
        }
        "push_topology_to_kreate" => {
            let Some(ep) = discover_kreate() else {
                return fail("실행 중인 Kreate 인스턴스(bridge.json)를 찾을 수 없습니다.".into());
            };
            let vf = args
                .get("volume_fraction")
                .and_then(Value::as_f64)
                .unwrap_or(0.35)
                .clamp(0.18, 0.65);
            let iters = args
                .get("iterations")
                .and_then(Value::as_u64)
                .unwrap_or(14)
                .clamp(8, 24) as usize;
            let cmap = match args
                .get("colormap")
                .and_then(Value::as_str)
                .unwrap_or("Ironbow")
            {
                "Turbo" => ColormapKind::Turbo,
                "Inferno" => ColormapKind::Inferno,
                "Viridis" => ColormapKind::Viridis,
                "Coolwarm" => ColormapKind::Coolwarm,
                _ => ColormapKind::Ironbow,
            };
            let cfg = TopologyOptConfig {
                volume_fraction: vf,
                iterations: iters,
                ..Default::default()
            };
            let topo = run_thermal_topology_opt(&cfg).map_err(ProtocolOrToolErr::ToolFailed)?;
            let (glb_path, imp) =
                push_topology_to_kreate(&ep, &topo, cmap).map_err(ProtocolOrToolErr::ToolFailed)?;
            text_ok(json!({
                "kreate_port": ep.port,
                "imported_glb_path": glb_path,
                "compliance_reduction_pct": topo.compliance_reduction_pct,
                "achieved_volume_fraction": topo.achieved_volume_fraction,
                "t_max_celsius": topo.t_max_c,
                "triangles": topo.extracted_mesh.indices.len(),
                "import_reply": imp
            }))
        }
        "push_flow_overlay_to_kreate" => {
            let Some(ep) = discover_kreate() else {
                return fail("실행 중인 Kreate 인스턴스(bridge.json)를 찾을 수 없습니다.".into());
            };
            let preset = match args
                .get("preset")
                .and_then(Value::as_str)
                .unwrap_or("CpuFinnedHeatsink")
            {
                "BatteryPackCooling" => ThermalPreset3D::BatteryPackCooling,
                "InsulatedSteamPipe" => ThermalPreset3D::InsulatedSteamPipe,
                "MultiChipPcb" => ThermalPreset3D::MultiChipPcb,
                "JetEngineTurbineBlade" | "JetTurbine" | "TurbineBlade" | "jet" => {
                    ThermalPreset3D::JetEngineTurbineBlade
                }
                "SealedChargerAdapter" | "charger" | "adapter" => {
                    ThermalPreset3D::SealedChargerAdapter
                }
                "HighPowerLedLamp" | "led" | "lamp" => ThermalPreset3D::HighPowerLedLamp,
                "LaptopHeatpipeCooler" | "laptop" | "heatpipe" => {
                    ThermalPreset3D::LaptopHeatpipeCooler
                }
                "MotorDriverEnclosure" | "motor" | "enclosure" => {
                    ThermalPreset3D::MotorDriverEnclosure
                }
                _ => ThermalPreset3D::CpuFinnedHeatsink,
            };
            let include_cfd = args
                .get("include_cfd")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let include_flux = args
                .get("include_flux")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let mut scene = ThermalScene3D::from_preset(preset);
            if include_cfd {
                scene.cfd.enabled = true;
                scene.cfd.inlet_velocity_m_s = args
                    .get("inlet_velocity_m_s")
                    .and_then(Value::as_f64)
                    .unwrap_or(3.5)
                    .clamp(0.1, 40.0);
            }
            let sol = solve_thermal_3d(&scene)
                .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            let (glb_path, n_lines, imp) =
                push_flow_overlay_to_kreate(&ep, &sol, include_cfd, include_flux)
                    .map_err(ProtocolOrToolErr::ToolFailed)?;
            text_ok(json!({
                "kreate_port": ep.port,
                "imported_glb_path": glb_path,
                "streamline_count": n_lines,
                "t_max_celsius": sol.t_max_k - 273.15,
                "import_reply": imp
            }))
        }
        "capture_kreate_viewport" => {
            let Some(ep) = discover_kreate() else {
                return fail("실행 중인 Kreate 인스턴스(bridge.json)를 찾을 수 없습니다.".into());
            };
            let save_p = args.get("path").and_then(Value::as_str).map(Path::new);
            let val =
                capture_kreate_viewport(&ep, save_p).map_err(ProtocolOrToolErr::ToolFailed)?;
            if let Some(b64) = val.get("png_base64").and_then(Value::as_str) {
                return Ok(vec![
                    json!({
                        "type": "image",
                        "mimeType": "image/png",
                        "data": b64
                    }),
                    json!({
                        "type": "text",
                        "text": serde_json::to_string_pretty(&json!({
                            "kreate_port": ep.port,
                            "saved_path": args.get("path")
                        })).unwrap_or_default()
                    }),
                ]);
            }
            text_ok(val)
        }
        "export_thermal_mesh" => {
            let Some(out_path) = args.get("output_path").and_then(Value::as_str) else {
                return fail("output_path 필수 (.glb 또는 .obj)".into());
            };
            let preset = match args
                .get("preset")
                .and_then(Value::as_str)
                .unwrap_or("CpuFinnedHeatsink")
            {
                "BatteryPackCooling" => ThermalPreset3D::BatteryPackCooling,
                "InsulatedSteamPipe" => ThermalPreset3D::InsulatedSteamPipe,
                "MultiChipPcb" => ThermalPreset3D::MultiChipPcb,
                "JetEngineTurbineBlade" | "JetTurbine" | "TurbineBlade" | "jet" => {
                    ThermalPreset3D::JetEngineTurbineBlade
                }
                "SealedChargerAdapter" | "charger" | "adapter" => {
                    ThermalPreset3D::SealedChargerAdapter
                }
                "HighPowerLedLamp" | "led" | "lamp" => ThermalPreset3D::HighPowerLedLamp,
                "LaptopHeatpipeCooler" | "laptop" | "heatpipe" => {
                    ThermalPreset3D::LaptopHeatpipeCooler
                }
                "MotorDriverEnclosure" | "motor" | "enclosure" => {
                    ThermalPreset3D::MotorDriverEnclosure
                }
                _ => ThermalPreset3D::CpuFinnedHeatsink,
            };
            let cmap = match args
                .get("colormap")
                .and_then(Value::as_str)
                .unwrap_or("Ironbow")
            {
                "Turbo" => ColormapKind::Turbo,
                "Inferno" => ColormapKind::Inferno,
                "Viridis" => ColormapKind::Viridis,
                "Coolwarm" => ColormapKind::Coolwarm,
                _ => ColormapKind::Ironbow,
            };
            let scene = ThermalScene3D::from_preset(preset);
            let sol = solve_thermal_3d(&scene)
                .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            let span = (sol.t_max_k - sol.t_min_k).max(0.5) as f32;
            let colors: Vec<[f32; 3]> = sol
                .vertex_temps_k
                .iter()
                .map(|&tk| cmap.sample((tk - sol.t_min_k as f32) / span))
                .collect();
            let path = Path::new(out_path);
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            if out_path.to_ascii_lowercase().ends_with(".obj") {
                export_thermal_obj(path, &sol.combined_mesh, &colors, &sol.vertex_temps_k)
                    .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            } else {
                export_thermal_glb(path, &sol.combined_mesh, &colors)
                    .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            }
            text_ok(json!({
                "exported_path": out_path,
                "vertices": sol.combined_mesh.positions.len(),
                "triangles": sol.combined_mesh.indices.len(),
                "t_min_celsius": sol.t_min_k - 273.15,
                "t_max_celsius": sol.t_max_k - 273.15
            }))
        }
        "export_thermal_report" => {
            let preset = match args
                .get("preset")
                .and_then(Value::as_str)
                .unwrap_or("CpuFinnedHeatsink")
            {
                "BatteryPackCooling" => ThermalPreset3D::BatteryPackCooling,
                "InsulatedSteamPipe" => ThermalPreset3D::InsulatedSteamPipe,
                "MultiChipPcb" => ThermalPreset3D::MultiChipPcb,
                "JetEngineTurbineBlade" | "JetTurbine" | "TurbineBlade" | "jet" => {
                    ThermalPreset3D::JetEngineTurbineBlade
                }
                "SealedChargerAdapter" | "charger" | "adapter" => {
                    ThermalPreset3D::SealedChargerAdapter
                }
                "HighPowerLedLamp" | "led" | "lamp" => ThermalPreset3D::HighPowerLedLamp,
                "LaptopHeatpipeCooler" | "laptop" | "heatpipe" => {
                    ThermalPreset3D::LaptopHeatpipeCooler
                }
                "MotorDriverEnclosure" | "motor" | "enclosure" => {
                    ThermalPreset3D::MotorDriverEnclosure
                }
                _ => ThermalPreset3D::CpuFinnedHeatsink,
            };
            let mut scene = ThermalScene3D::from_preset(preset);
            if let Some(v) = args.get("enable_cfd").and_then(Value::as_bool) {
                scene.cfd.enabled = v;
                scene.cfd.t_inlet_k = scene.t_ambient_k;
            }
            if let Some(v) = args.get("cfd_velocity_m_s").and_then(Value::as_f64) {
                scene.cfd.inlet_velocity_m_s = v;
            }
            if let Some(v) = args.get("transient_duration_s").and_then(Value::as_f64) {
                scene.transient_duration_s = v;
            }
            if let Some(v) = args
                .get("contact_resistance_m2_k_w")
                .and_then(Value::as_f64)
            {
                scene.default_contact_resistance_m2_k_w = v.max(0.0);
            }
            let sol = solve_thermal_3d(&scene)
                .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;

            let mut written_html = None;
            let mut written_csv = None;
            if let Some(hp) = args.get("html_path").and_then(Value::as_str) {
                let p = Path::new(hp);
                if let Some(parent) = p.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let png_b64 = try_call_live_kthermo_gui("capture_viewport", &json!({}))
                    .and_then(Result::ok)
                    .and_then(|v| {
                        v.get("png_base64")
                            .and_then(Value::as_str)
                            .map(str::to_string)
                    });
                export_thermal_html_report(p, &scene, &sol, png_b64.as_deref())
                    .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
                written_html = Some(hp.to_string());
            }
            if let Some(cp) = args.get("csv_path").and_then(Value::as_str) {
                let p = Path::new(cp);
                if let Some(parent) = p.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                export_thermal_csv(p, &scene, &sol)
                    .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
                written_csv = Some(cp.to_string());
            }
            if written_html.is_none() && written_csv.is_none() {
                return fail("html_path 또는 csv_path 중 하나 이상을 지정해야 합니다.".into());
            }
            text_ok(json!({
                "html_path": written_html,
                "csv_path": written_csv,
                "t_max_celsius": sol.t_max_k - 273.15,
                "r_theta_ja_k_w": sol.r_theta_ja_k_w,
                "cfd_pressure_drop_pa": sol.cfd_result.as_ref().map(|c| c.pressure_drop_pa),
                "diagnosis_ko": sol.diagnosis_ko
            }))
        }
        "capture_thermal_viewport" => {
            if let Some(res) = try_call_live_kthermo_gui("capture_viewport", args) {
                match res {
                    Ok(val) => {
                        if let Some(b64) = val.get("png_base64").and_then(Value::as_str) {
                            return Ok(vec![
                                json!({
                                    "type": "image",
                                    "mimeType": "image/png",
                                    "data": b64
                                }),
                                json!({
                                    "type": "text",
                                    "text": serde_json::to_string_pretty(&json!({
                                        "width": val.get("width"),
                                        "height": val.get("height"),
                                        "t_min_celsius": val.get("t_min_celsius"),
                                        "t_max_celsius": val.get("t_max_celsius"),
                                        "saved_path": val.get("saved_path")
                                    })).unwrap_or_default()
                                }),
                            ]);
                        }
                        text_ok(val)
                    }
                    Err(e) => fail(e),
                }
            } else {
                fail("KThermo 데스크톱 창이 열려 있지 않아 실시간 뷰포트 캡처를 건너뛰었습니다. (솔버 계산 도구는 창 없이도 모두 작동합니다)".into())
            }
        }
        "mesh_convergence_study" => {
            let preset = match args
                .get("preset")
                .and_then(Value::as_str)
                .unwrap_or("CpuFinnedHeatsink")
            {
                "BatteryPackCooling" => ThermalPreset3D::BatteryPackCooling,
                "InsulatedSteamPipe" => ThermalPreset3D::InsulatedSteamPipe,
                "MultiChipPcb" => ThermalPreset3D::MultiChipPcb,
                "JetEngineTurbineBlade" | "JetTurbine" | "TurbineBlade" | "jet" => {
                    ThermalPreset3D::JetEngineTurbineBlade
                }
                "SealedChargerAdapter" | "charger" | "adapter" => {
                    ThermalPreset3D::SealedChargerAdapter
                }
                "HighPowerLedLamp" | "led" | "lamp" => ThermalPreset3D::HighPowerLedLamp,
                "LaptopHeatpipeCooler" | "laptop" | "heatpipe" => {
                    ThermalPreset3D::LaptopHeatpipeCooler
                }
                "MotorDriverEnclosure" | "motor" | "enclosure" => {
                    ThermalPreset3D::MotorDriverEnclosure
                }
                _ => ThermalPreset3D::CpuFinnedHeatsink,
            };
            let resolutions: Vec<usize> = args
                .get("resolutions")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_u64)
                        .map(|v| v as usize)
                        .collect()
                })
                .filter(|v: &Vec<usize>| v.len() >= 2)
                .unwrap_or_else(|| vec![20, 30, 42]);
            let scene = ThermalScene3D::from_preset(preset);
            let study = run_mesh_convergence_study(&scene, &resolutions)
                .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            text_ok(serde_json::to_value(&study).unwrap_or_default())
        }
        "sample_thermal_probes" => {
            let preset = match args
                .get("preset")
                .and_then(Value::as_str)
                .unwrap_or("CpuFinnedHeatsink")
            {
                "BatteryPackCooling" => ThermalPreset3D::BatteryPackCooling,
                "InsulatedSteamPipe" => ThermalPreset3D::InsulatedSteamPipe,
                "MultiChipPcb" => ThermalPreset3D::MultiChipPcb,
                "JetEngineTurbineBlade" | "JetTurbine" | "TurbineBlade" | "jet" => {
                    ThermalPreset3D::JetEngineTurbineBlade
                }
                "SealedChargerAdapter" | "charger" | "adapter" => {
                    ThermalPreset3D::SealedChargerAdapter
                }
                "HighPowerLedLamp" | "led" | "lamp" => ThermalPreset3D::HighPowerLedLamp,
                "LaptopHeatpipeCooler" | "laptop" | "heatpipe" => {
                    ThermalPreset3D::LaptopHeatpipeCooler
                }
                "MotorDriverEnclosure" | "motor" | "enclosure" => {
                    ThermalPreset3D::MotorDriverEnclosure
                }
                _ => ThermalPreset3D::CpuFinnedHeatsink,
            };
            let mut scene = ThermalScene3D::from_preset(preset);
            if let Some(res) = args.get("grid_resolution").and_then(Value::as_u64) {
                scene.grid_resolution = (res as usize).clamp(16, 72);
            }
            if let Some(arr) = args.get("probes").and_then(Value::as_array) {
                for item in arr {
                    let pname = item
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("TC_Custom")
                        .to_string();
                    if let Some(p) = item.get("pos_mm").and_then(Value::as_array) {
                        if p.len() == 3 {
                            let x = p[0].as_f64().unwrap_or(0.0) as f32 * 1e-3;
                            let y = p[1].as_f64().unwrap_or(0.0) as f32 * 1e-3;
                            let z = p[2].as_f64().unwrap_or(0.0) as f32 * 1e-3;
                            scene.probes.push(ThermalProbe {
                                name: pname,
                                pos_m: [x, y, z],
                            });
                        }
                    }
                }
            }
            let axis_str = args.get("line_axis").and_then(Value::as_str).unwrap_or("X");
            let axis_idx = match axis_str {
                "Y" | "y" => 1,
                "Z" | "z" => 2,
                _ => 0,
            };
            let n_samples = args.get("n_samples").and_then(Value::as_u64).unwrap_or(32) as usize;
            let sol = solve_thermal_3d(&scene)
                .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            let line = sample_line_profile(&sol, axis_idx, 0.5, 0.5, n_samples);
            text_ok(json!({
                "title": scene.title,
                "t_max_celsius": sol.t_max_k - 273.15,
                "probe_readings": sol.probe_readings,
                "line_axis": axis_str,
                "line_profile": line
            }))
        }
        "audit_thermal_design" => {
            let preset = match args
                .get("preset")
                .and_then(Value::as_str)
                .unwrap_or("CpuFinnedHeatsink")
            {
                "BatteryPackCooling" => ThermalPreset3D::BatteryPackCooling,
                "InsulatedSteamPipe" => ThermalPreset3D::InsulatedSteamPipe,
                "MultiChipPcb" => ThermalPreset3D::MultiChipPcb,
                "JetEngineTurbineBlade" | "JetTurbine" | "TurbineBlade" | "jet" => {
                    ThermalPreset3D::JetEngineTurbineBlade
                }
                "SealedChargerAdapter" | "charger" | "adapter" => {
                    ThermalPreset3D::SealedChargerAdapter
                }
                "HighPowerLedLamp" | "led" | "lamp" => ThermalPreset3D::HighPowerLedLamp,
                "LaptopHeatpipeCooler" | "laptop" | "heatpipe" => {
                    ThermalPreset3D::LaptopHeatpipeCooler
                }
                "MotorDriverEnclosure" | "motor" | "enclosure" => {
                    ThermalPreset3D::MotorDriverEnclosure
                }
                _ => ThermalPreset3D::CpuFinnedHeatsink,
            };
            let mut scene = ThermalScene3D::from_preset(preset);
            if let Some(res) = args.get("grid_resolution").and_then(Value::as_u64) {
                scene.grid_resolution = (res as usize).clamp(16, 72);
            }
            if let Some(tlim) = args.get("target_max_temp_c").and_then(Value::as_f64) {
                scene.criteria.target_max_temp_c = Some(tlim);
            }
            if let Some(m) = args.get("min_temp_margin_c").and_then(Value::as_f64) {
                scene.criteria.min_temp_margin_c = m.max(0.0);
            }
            if let Some(fos) = args.get("min_stress_fos").and_then(Value::as_f64) {
                scene.criteria.min_stress_fos = fos.max(1.0);
            }
            if let Some(dp) = args.get("max_pressure_drop_pa").and_then(Value::as_f64) {
                scene.criteria.max_pressure_drop_pa = Some(dp.max(1.0));
            }
            if let Some(v) = args.get("enable_cfd").and_then(Value::as_bool) {
                scene.cfd.enabled = v;
                scene.cfd.t_inlet_k = scene.t_ambient_k;
            }
            if let Some(v) = args.get("cfd_velocity_m_s").and_then(Value::as_f64) {
                scene.cfd.inlet_velocity_m_s = v;
            }
            let sol = solve_thermal_3d(&scene)
                .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            text_ok(json!({
                "title": scene.title,
                "t_max_celsius": sol.t_max_k - 273.15,
                "max_thermal_stress_mpa": sol.max_thermal_stress_mpa,
                "r_theta_ja_k_w": sol.r_theta_ja_k_w,
                "pressure_drop_pa": sol.cfd_result.as_ref().map(|c| c.pressure_drop_pa),
                "spec_audit": sol.spec_audit,
                "probe_readings": sol.probe_readings,
                "diagnosis_ko": sol.diagnosis_ko,
                "diagnosis_en": sol.diagnosis_en
            }))
        }
        "import_cad_inspect" => {
            let Some(path_str) = args.get("path").and_then(Value::as_str) else {
                return fail("missing required parameter `path`".into());
            };
            let path = Path::new(path_str);
            if is_kreate_native_extension(path) {
                let mut bodies = load_kreate_or_cad_file(
                    path,
                    SolidMaterialId::Aluminum6063,
                    &std::collections::BTreeMap::new(),
                )
                .map_err(ProtocolOrToolErr::ToolFailed)?;
                let solids_meta: Vec<Value> = bodies
                    .iter()
                    .map(|b| {
                        let (mn, mx) = b.mesh.bounds();
                        json!({
                            "name": b.name,
                            "material": format!("{:?}", b.material),
                            "vertices": b.mesh.positions.len(),
                            "triangles": b.mesh.indices.len(),
                            "size_mm": [
                                (mx[0] - mn[0]) * 1e3,
                                (mx[1] - mn[1]) * 1e3,
                                (mx[2] - mn[2]) * 1e3
                            ]
                        })
                    })
                    .collect();
                let solve_now = args
                    .get("solve_thermal")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let thermal_summary = if solve_now {
                    if let Some(q) = args.get("heat_power_w").and_then(Value::as_f64) {
                        if let Some(first) = bodies.first_mut() {
                            first.heat_power_w = q.max(0.0);
                        }
                    }
                    let res = args
                        .get("grid_resolution")
                        .and_then(Value::as_u64)
                        .unwrap_or(28) as usize;
                    let scene = ThermalScene3D {
                        title: path_str.to_string(),
                        bodies,
                        grid_resolution: res.clamp(16, 64),
                        ..ThermalScene3D::default()
                    };
                    let sol = solve_thermal_3d(&scene)
                        .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
                    Some(json!({
                        "t_max_celsius": sol.t_max_k - 273.15,
                        "r_theta_ja_k_w": sol.r_theta_ja_k_w,
                        "spec_audit": sol.spec_audit,
                        "jedec_metrics": sol.jedec_metrics
                    }))
                } else {
                    None
                };
                let ext = path
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("kreate")
                    .to_ascii_uppercase();
                return text_ok(json!({
                    "format": format!("Kreate Native ({ext})"),
                    "solid_count": solids_meta.len(),
                    "solids": solids_meta,
                    "thermal_result": thermal_summary
                }));
            }
            let cad_unit = match args
                .get("cad_unit")
                .and_then(Value::as_str)
                .unwrap_or("AutoDetect")
            {
                "mm" | "Millimeters" => CadLengthUnit::Millimeters,
                "m" | "Meters" => CadLengthUnit::Meters,
                "in" | "inch" | "Inches" => CadLengthUnit::Inches,
                _ => CadLengthUnit::AutoDetect,
            };
            let asm = import_cad_assembly_with_unit(Path::new(path_str), cad_unit)
                .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            let solids_meta: Vec<Value> = asm
                .solids
                .iter()
                .map(|s| {
                    let (mn, mx) = s.mesh.bounds();
                    json!({
                        "name": s.name,
                        "vertices": s.mesh.positions.len(),
                        "triangles": s.mesh.indices.len(),
                        "size_mm": [
                            (mx[0] - mn[0]) * 1e3,
                            (mx[1] - mn[1]) * 1e3,
                            (mx[2] - mn[2]) * 1e3
                        ]
                    })
                })
                .collect();
            let solve_now = args
                .get("solve_thermal")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let thermal_summary = if solve_now {
                let q = args
                    .get("heat_power_w")
                    .and_then(Value::as_f64)
                    .unwrap_or(45.0);
                let res = args
                    .get("grid_resolution")
                    .and_then(Value::as_u64)
                    .unwrap_or(28) as usize;
                let bodies: Vec<BodyPart> = asm
                    .solids
                    .into_iter()
                    .enumerate()
                    .map(|(i, s)| BodyPart {
                        material: infer_material_from_name(&s.name)
                            .unwrap_or(SolidMaterialId::Aluminum6063),
                        name: s.name,
                        mesh: s.mesh,
                        shape: VolumeShape::CustomMesh,
                        heat_power_w: if i == 0 { q } else { 0.0 },
                        fixed_temperature_k: None,
                        custom_material: None,
                        load_profile: HeatLoadProfile::Constant,
                    })
                    .collect();
                let scene = ThermalScene3D {
                    title: path_str.to_string(),
                    bodies,
                    grid_resolution: res.clamp(16, 64),
                    ..ThermalScene3D::default()
                };
                let sol = solve_thermal_3d(&scene)
                    .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
                Some(json!({
                    "t_max_celsius": sol.t_max_k - 273.15,
                    "r_theta_ja_k_w": sol.r_theta_ja_k_w,
                    "spec_audit": sol.spec_audit,
                    "jedec_metrics": sol.jedec_metrics
                }))
            } else {
                None
            };
            text_ok(json!({
                "format": asm.format.label(),
                "applied_unit": asm.applied_unit.label_en(),
                "scale_factor": asm.scale_factor,
                "raw_max_dim": asm.raw_max_dim,
                "entity_count": asm.entity_count,
                "solid_count": solids_meta.len(),
                "solids": solids_meta,
                "thermal_result": thermal_summary
            }))
        }
        "run_doe_matrix" => {
            let preset = match args
                .get("preset")
                .and_then(Value::as_str)
                .unwrap_or("CpuFinnedHeatsink")
            {
                "BatteryPackCooling" => ThermalPreset3D::BatteryPackCooling,
                "InsulatedSteamPipe" => ThermalPreset3D::InsulatedSteamPipe,
                "MultiChipPcb" => ThermalPreset3D::MultiChipPcb,
                "JetEngineTurbineBlade" | "JetTurbine" | "TurbineBlade" | "jet" => {
                    ThermalPreset3D::JetEngineTurbineBlade
                }
                "SealedChargerAdapter" | "charger" | "adapter" => {
                    ThermalPreset3D::SealedChargerAdapter
                }
                "HighPowerLedLamp" | "led" | "lamp" => ThermalPreset3D::HighPowerLedLamp,
                "LaptopHeatpipeCooler" | "laptop" | "heatpipe" => {
                    ThermalPreset3D::LaptopHeatpipeCooler
                }
                "MotorDriverEnclosure" | "motor" | "enclosure" => {
                    ThermalPreset3D::MotorDriverEnclosure
                }
                _ => ThermalPreset3D::CpuFinnedHeatsink,
            };
            let tpl = DoeTemplate::from_name(
                args.get("template")
                    .and_then(Value::as_str)
                    .unwrap_or("MaterialVsAirflow"),
            );
            let res = args
                .get("grid_resolution")
                .and_then(Value::as_u64)
                .unwrap_or(22) as usize;
            let scene = ThermalScene3D::from_preset(preset);
            let scenarios = build_doe_template_scenarios(&scene, tpl);
            let doe = run_doe_matrix(&scene, tpl.label_en(), &scenarios, res)
                .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            if let Some(p) = args.get("csv_path").and_then(Value::as_str) {
                export_doe_csv(Path::new(p), &doe)
                    .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            }
            if let Some(p) = args.get("html_path").and_then(Value::as_str) {
                export_doe_html(Path::new(p), &doe)
                    .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            }
            text_ok(serde_json::to_value(&doe).unwrap_or_default())
        }
        "jedec_thermal_report" => {
            let preset = match args
                .get("preset")
                .and_then(Value::as_str)
                .unwrap_or("CpuFinnedHeatsink")
            {
                "BatteryPackCooling" => ThermalPreset3D::BatteryPackCooling,
                "MultiChipPcb" => ThermalPreset3D::MultiChipPcb,
                "JetEngineTurbineBlade" | "JetTurbine" | "TurbineBlade" | "jet" => {
                    ThermalPreset3D::JetEngineTurbineBlade
                }
                "SealedChargerAdapter" | "charger" | "adapter" => {
                    ThermalPreset3D::SealedChargerAdapter
                }
                "HighPowerLedLamp" | "led" | "lamp" => ThermalPreset3D::HighPowerLedLamp,
                "LaptopHeatpipeCooler" | "laptop" | "heatpipe" => {
                    ThermalPreset3D::LaptopHeatpipeCooler
                }
                "MotorDriverEnclosure" | "motor" | "enclosure" => {
                    ThermalPreset3D::MotorDriverEnclosure
                }
                _ => ThermalPreset3D::CpuFinnedHeatsink,
            };
            let mut scene = ThermalScene3D::from_preset(preset);
            if let Some(res) = args.get("grid_resolution").and_then(Value::as_u64) {
                scene.grid_resolution = (res as usize).clamp(16, 64);
            }
            if let Some(q) = args.get("heat_power_w").and_then(Value::as_f64) {
                if let Some(src) = scene.bodies.iter_mut().find(|b| b.heat_power_w > 0.0) {
                    src.heat_power_w = q.max(0.1);
                }
            }
            if let Some(ta) = args.get("t_ambient_c").and_then(Value::as_f64) {
                scene.t_ambient_k = ta + 273.15;
                scene.cfd.t_inlet_k = scene.t_ambient_k;
            }
            if let Some(v) = args.get("enable_cfd").and_then(Value::as_bool) {
                scene.cfd.enabled = v;
            }
            if let Some(v) = args.get("cfd_velocity_m_s").and_then(Value::as_f64) {
                scene.cfd.inlet_velocity_m_s = v;
            }
            let sol = solve_thermal_3d(&scene)
                .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            let Some(jm) = sol.jedec_metrics.as_ref() else {
                return fail("발열 부품이 없어 JEDEC 열저항을 계산할 수 없습니다".into());
            };
            if let Some(p) = args.get("csv_path").and_then(Value::as_str) {
                export_jedec_csv(Path::new(p), &scene, jm)
                    .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            }
            text_ok(serde_json::to_value(jm).unwrap_or_default())
        }
        "extract_rc_thermal_network" => {
            let preset = match args
                .get("preset")
                .and_then(Value::as_str)
                .unwrap_or("CpuFinnedHeatsink")
            {
                "BatteryPackCooling" => ThermalPreset3D::BatteryPackCooling,
                "MultiChipPcb" => ThermalPreset3D::MultiChipPcb,
                "JetEngineTurbineBlade" | "JetTurbine" | "TurbineBlade" | "jet" => {
                    ThermalPreset3D::JetEngineTurbineBlade
                }
                "SealedChargerAdapter" | "charger" | "adapter" => {
                    ThermalPreset3D::SealedChargerAdapter
                }
                "HighPowerLedLamp" | "led" | "lamp" => ThermalPreset3D::HighPowerLedLamp,
                "LaptopHeatpipeCooler" | "laptop" | "heatpipe" => {
                    ThermalPreset3D::LaptopHeatpipeCooler
                }
                "MotorDriverEnclosure" | "motor" | "enclosure" => {
                    ThermalPreset3D::MotorDriverEnclosure
                }
                _ => ThermalPreset3D::CpuFinnedHeatsink,
            };
            let n_stages = args.get("n_stages").and_then(Value::as_u64).unwrap_or(4) as usize;
            let scene = ThermalScene3D::from_preset(preset);
            let rc = extract_rc_thermal_network(&scene, None, n_stages)
                .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            if let Some(p) = args.get("spice_path").and_then(Value::as_str) {
                export_spice_netlist(Path::new(p), &rc)
                    .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            }
            text_ok(serde_json::to_value(&rc).unwrap_or_default())
        }
        "calibrate_thermal_model" => {
            let preset = match args
                .get("preset")
                .and_then(Value::as_str)
                .unwrap_or("CpuFinnedHeatsink")
            {
                "BatteryPackCooling" => ThermalPreset3D::BatteryPackCooling,
                "MultiChipPcb" => ThermalPreset3D::MultiChipPcb,
                "JetEngineTurbineBlade" | "JetTurbine" | "TurbineBlade" | "jet" => {
                    ThermalPreset3D::JetEngineTurbineBlade
                }
                "SealedChargerAdapter" | "charger" | "adapter" => {
                    ThermalPreset3D::SealedChargerAdapter
                }
                "HighPowerLedLamp" | "led" | "lamp" => ThermalPreset3D::HighPowerLedLamp,
                "LaptopHeatpipeCooler" | "laptop" | "heatpipe" => {
                    ThermalPreset3D::LaptopHeatpipeCooler
                }
                "MotorDriverEnclosure" | "motor" | "enclosure" => {
                    ThermalPreset3D::MotorDriverEnclosure
                }
                _ => ThermalPreset3D::CpuFinnedHeatsink,
            };
            let Some(arr) = args.get("measured_probes").and_then(Value::as_array) else {
                return fail("missing required array `measured_probes`".into());
            };
            let mut measured = Vec::new();
            for (idx, item) in arr.iter().enumerate() {
                let Some(pos) = item.get("pos_mm").and_then(Value::as_array) else {
                    continue;
                };
                if pos.len() < 3 {
                    continue;
                }
                let Some(tc) = item.get("measured_t_c").and_then(Value::as_f64) else {
                    continue;
                };
                measured.push(MeasuredProbePoint {
                    name: item
                        .get("name")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("TC{}", idx + 1)),
                    pos_m: [
                        pos[0].as_f64().unwrap_or(0.0) as f32 * 1e-3,
                        pos[1].as_f64().unwrap_or(0.0) as f32 * 1e-3,
                        pos[2].as_f64().unwrap_or(0.0) as f32 * 1e-3,
                    ],
                    measured_t_c: tc,
                });
            }
            let res = args
                .get("grid_resolution")
                .and_then(Value::as_u64)
                .unwrap_or(20) as usize;
            let scene = ThermalScene3D::from_preset(preset);
            let cal = calibrate_thermal_model(&scene, &measured, res)
                .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            text_ok(serde_json::to_value(&cal).unwrap_or_default())
        }
        "solve_fan_and_flow_network" => {
            let preset = match args
                .get("preset")
                .and_then(Value::as_str)
                .unwrap_or("CpuFinnedHeatsink")
            {
                "BatteryPackCooling" => ThermalPreset3D::BatteryPackCooling,
                "MultiChipPcb" => ThermalPreset3D::MultiChipPcb,
                "JetEngineTurbineBlade" | "JetTurbine" | "TurbineBlade" | "jet" => {
                    ThermalPreset3D::JetEngineTurbineBlade
                }
                "SealedChargerAdapter" | "charger" | "adapter" => {
                    ThermalPreset3D::SealedChargerAdapter
                }
                "HighPowerLedLamp" | "led" | "lamp" => ThermalPreset3D::HighPowerLedLamp,
                "LaptopHeatpipeCooler" | "laptop" | "heatpipe" => {
                    ThermalPreset3D::LaptopHeatpipeCooler
                }
                "MotorDriverEnclosure" | "motor" | "enclosure" => {
                    ThermalPreset3D::MotorDriverEnclosure
                }
                _ => ThermalPreset3D::CpuFinnedHeatsink,
            };
            let fan = FanCurvePreset::from_name(
                args.get("fan_preset")
                    .and_then(Value::as_str)
                    .unwrap_or("Server80mmHighStatic"),
            );
            let m_flow = args
                .get("manifold_mass_flow_kg_s")
                .and_then(Value::as_f64)
                .unwrap_or(0.08);
            let scene = ThermalScene3D::from_preset(preset);
            let fan_op = solve_fan_operating_point(&scene, fan);
            let branches = default_ev_manifold_branches();
            let net = solve_parallel_flow_network(FluidKind::Water, 295.15, m_flow, &branches)
                .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            text_ok(json!({
                "fan_operating_point": fan_op,
                "parallel_flow_network": net
            }))
        }
        "run_vv_benchmarks" => {
            let res =
                run_vv_benchmarks().map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            if let Some(p) = args.get("html_path").and_then(Value::as_str) {
                export_vv_certificate_html(Path::new(p), &res)
                    .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            }
            text_ok(serde_json::to_value(&res).unwrap_or_default())
        }
        "check_updates" => {
            let mut settings = kthermo_core::updater::load_settings();
            if let Some(pre) = args.get("include_prereleases").and_then(Value::as_bool) {
                settings.include_prereleases = pre;
            }
            let chk = kthermo_core::updater::check_for_updates(&settings)
                .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            text_ok(serde_json::to_value(&chk).unwrap_or_default())
        }
        "run_cfd_3d_navier_stokes" => {
            let preset = match args
                .get("preset")
                .and_then(Value::as_str)
                .unwrap_or("CpuFinnedHeatsink")
            {
                "BatteryPackCooling" => ThermalPreset3D::BatteryPackCooling,
                "InsulatedSteamPipe" => ThermalPreset3D::InsulatedSteamPipe,
                "MultiChipPcb" => ThermalPreset3D::MultiChipPcb,
                "JetEngineTurbineBlade" => ThermalPreset3D::JetEngineTurbineBlade,
                "SealedChargerAdapter" | "charger" | "adapter" => {
                    ThermalPreset3D::SealedChargerAdapter
                }
                "HighPowerLedLamp" | "led" | "lamp" => ThermalPreset3D::HighPowerLedLamp,
                "LaptopHeatpipeCooler" | "laptop" | "heatpipe" => {
                    ThermalPreset3D::LaptopHeatpipeCooler
                }
                "MotorDriverEnclosure" | "motor" | "enclosure" => {
                    ThermalPreset3D::MotorDriverEnclosure
                }
                _ => ThermalPreset3D::CpuFinnedHeatsink,
            };
            let mut scene = ThermalScene3D::from_preset(preset);
            scene.grid_resolution = args
                .get("grid_resolution")
                .and_then(Value::as_u64)
                .unwrap_or(24) as usize;
            let sol = solve_thermal_3d(&scene)
                .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            let mut cfg = Cfd3DConfig::default();
            if let Some(v) = args.get("inlet_velocity_m_s").and_then(Value::as_f64) {
                cfg.inlet_velocity_m_s = v.max(0.0);
            }
            if let Some(b) = args.get("enable_buoyancy").and_then(Value::as_bool) {
                cfg.enable_buoyancy = b;
            }
            if let Some(ax) = args.get("axis").and_then(Value::as_str) {
                cfg.axis = match ax {
                    "PosX" => CfdFlowAxis::PosX,
                    "NegX" => CfdFlowAxis::NegX,
                    "NegY" => CfdFlowAxis::NegY,
                    _ => CfdFlowAxis::PosY,
                };
            }
            let cfd =
                solve_cfd_3d_navier_stokes(&sol, &cfg).map_err(ProtocolOrToolErr::ToolFailed)?;
            text_ok(json!({
                "dims": cfd.dims,
                "max_speed_m_s": cfd.max_speed_m_s,
                "max_buoyancy_w_m_s": cfd.max_buoyancy_w_m_s,
                "pressure_drop_pa": cfd.pressure_drop_pa,
                "t_outlet_max_c": cfd.t_outlet_max_c,
                "max_divergence": cfd.max_divergence,
                "streamlines_count": cfd.streamlines.len()
            }))
        }
        "run_s2s_radiation" => {
            let preset = match args
                .get("preset")
                .and_then(Value::as_str)
                .unwrap_or("MultiChipPcb")
            {
                "BatteryPackCooling" => ThermalPreset3D::BatteryPackCooling,
                "InsulatedSteamPipe" => ThermalPreset3D::InsulatedSteamPipe,
                "CpuFinnedHeatsink" => ThermalPreset3D::CpuFinnedHeatsink,
                "JetEngineTurbineBlade" => ThermalPreset3D::JetEngineTurbineBlade,
                "SealedChargerAdapter" | "charger" | "adapter" => {
                    ThermalPreset3D::SealedChargerAdapter
                }
                "HighPowerLedLamp" | "led" | "lamp" => ThermalPreset3D::HighPowerLedLamp,
                "LaptopHeatpipeCooler" | "laptop" | "heatpipe" => {
                    ThermalPreset3D::LaptopHeatpipeCooler
                }
                "MotorDriverEnclosure" | "motor" | "enclosure" => {
                    ThermalPreset3D::MotorDriverEnclosure
                }
                _ => ThermalPreset3D::MultiChipPcb,
            };
            let mut scene = ThermalScene3D::from_preset(preset);
            scene.grid_resolution = args
                .get("grid_resolution")
                .and_then(Value::as_u64)
                .unwrap_or(24) as usize;
            let sol = solve_thermal_3d(&scene)
                .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            let s2s = analyze_scene_s2s_radiation(&scene, &sol);
            let extras = if args
                .get("include_industry_extras")
                .and_then(Value::as_bool)
                .unwrap_or(true)
            {
                let pcb = compute_pcb_effective_k(&PcbViaSpec::default());
                let joule = solve_joule_heating(&JouleHeatingSpec::default());
                let delphi = extract_delphi_ctm(&scene, &sol);
                Some(json!({
                    "pcb_effective_k": pcb,
                    "joule_heating": joule,
                    "delphi_ctm": delphi
                }))
            } else {
                None
            };
            text_ok(json!({
                "s2s_radiation": s2s,
                "industry_extras": extras
            }))
        }
        "run_battery_thermal_runaway" => {
            let mut cfg = BatteryRunawayConfig::default();
            if let Some(n) = args.get("n_cells").and_then(Value::as_u64) {
                cfg.n_cells = (n as usize).clamp(3, 10);
            }
            if let Some(t) = args.get("barrier_thickness_mm").and_then(Value::as_f64) {
                cfg.barrier_thickness_mm = t.max(0.2);
            }
            if let Some(k) = args.get("barrier_k_w_m_k").and_then(Value::as_f64) {
                cfg.barrier_k_w_m_k = k.max(0.005);
            }
            if let Some(g) = args.get("cooling_g_w_k").and_then(Value::as_f64) {
                cfg.cooling_g_w_k = g.max(0.1);
            }
            let res = simulate_battery_thermal_runaway(&cfg);
            text_ok(serde_json::to_value(&res).unwrap_or_default())
        }
        "run_pareto_optimization" => {
            let mut cfg = ParetoOptConfig::default();
            if let Some(q) = args.get("heat_load_w").and_then(Value::as_f64) {
                cfg.heat_load_w = q.max(5.0);
            }
            if let Some(t) = args.get("max_temp_limit_c").and_then(Value::as_f64) {
                cfg.max_temp_limit_c = t;
            }
            if let Some(p) = args.get("population_size").and_then(Value::as_u64) {
                cfg.population_size = (p as usize).clamp(16, 120);
            }
            if let Some(g) = args.get("generations").and_then(Value::as_u64) {
                cfg.generations = (g as usize).clamp(8, 80);
            }
            let res = run_pareto_optimization(&cfg);
            text_ok(serde_json::to_value(&res).unwrap_or_default())
        }
        "run_monte_carlo_uq" => {
            let mut cfg = MonteCarloUqConfig::default();
            if let Some(v) = args.get("nominal_power_w").and_then(Value::as_f64) {
                cfg.nominal_power_w = v;
            }
            if let Some(v) = args.get("nominal_r_theta_k_w").and_then(Value::as_f64) {
                cfg.nominal_r_theta_k_w = v;
            }
            if let Some(v) = args.get("nominal_r_tim_k_w").and_then(Value::as_f64) {
                cfg.nominal_r_tim_k_w = v;
            }
            if let Some(v) = args.get("target_max_temp_c").and_then(Value::as_f64) {
                cfg.target_max_temp_c = v;
            }
            if let Some(n) = args.get("n_samples").and_then(Value::as_u64) {
                cfg.n_samples = (n as usize).clamp(100, 10_000);
            }
            let res = run_monte_carlo_uq(&cfg);
            text_ok(serde_json::to_value(&res).unwrap_or_default())
        }
        "run_topology_optimization" => {
            let mut cfg = TopologyOptConfig::default();
            if let Some(vf) = args.get("volume_fraction").and_then(Value::as_f64) {
                cfg.volume_fraction = vf.clamp(0.15, 0.70);
            }
            if let Some(q) = args.get("heat_load_w").and_then(Value::as_f64) {
                cfg.heat_load_w = q.max(5.0);
            }
            if let Some(k) = args.get("k_solid_w_m_k").and_then(Value::as_f64) {
                cfg.k_solid_w_m_k = k.max(10.0);
            }
            let nx = args.get("nx").and_then(Value::as_u64).unwrap_or(12) as usize;
            let ny = args.get("ny").and_then(Value::as_u64).unwrap_or(12) as usize;
            let nz = args.get("nz").and_then(Value::as_u64).unwrap_or(6) as usize;
            cfg.dims = [nx.clamp(6, 20), ny.clamp(6, 20), nz.clamp(4, 12)];
            let res = run_thermal_topology_opt(&cfg).map_err(ProtocolOrToolErr::ToolFailed)?;
            text_ok(json!({
                "dims": res.dims,
                "initial_compliance": res.initial_compliance,
                "final_compliance": res.final_compliance,
                "compliance_reduction_pct": res.compliance_reduction_pct,
                "achieved_volume_fraction": res.achieved_volume_fraction,
                "t_max_c": res.t_max_c,
                "extracted_vertices": res.extracted_mesh.positions.len(),
                "extracted_triangles": res.extracted_mesh.indices.len() / 3
            }))
        }
        "export_cae_artifacts" => {
            let preset = match args
                .get("preset")
                .and_then(Value::as_str)
                .unwrap_or("CpuFinnedHeatsink")
            {
                "BatteryPackCooling" => ThermalPreset3D::BatteryPackCooling,
                "InsulatedSteamPipe" => ThermalPreset3D::InsulatedSteamPipe,
                "MultiChipPcb" => ThermalPreset3D::MultiChipPcb,
                "JetEngineTurbineBlade" => ThermalPreset3D::JetEngineTurbineBlade,
                "SealedChargerAdapter" | "charger" | "adapter" => {
                    ThermalPreset3D::SealedChargerAdapter
                }
                "HighPowerLedLamp" | "led" | "lamp" => ThermalPreset3D::HighPowerLedLamp,
                "LaptopHeatpipeCooler" | "laptop" | "heatpipe" => {
                    ThermalPreset3D::LaptopHeatpipeCooler
                }
                "MotorDriverEnclosure" | "motor" | "enclosure" => {
                    ThermalPreset3D::MotorDriverEnclosure
                }
                _ => ThermalPreset3D::CpuFinnedHeatsink,
            };
            let mut scene = ThermalScene3D::from_preset(preset);
            scene.grid_resolution = args
                .get("grid_resolution")
                .and_then(Value::as_u64)
                .unwrap_or(24) as usize;
            let sol = solve_thermal_3d(&scene)
                .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
            let mut exported = json!({
                "t_max_celsius": sol.t_max_k - 273.15,
                "vtk_exported": Value::Null,
                "fmu_exported": Value::Null,
                "pdf_exported": Value::Null
            });
            if let Some(vtk) = args.get("vtk_path").and_then(Value::as_str) {
                export_vtk_volume(&sol, Path::new(vtk)).map_err(ProtocolOrToolErr::ToolFailed)?;
                exported["vtk_exported"] = json!(vtk);
            }
            if let Some(fmu_dir) = args.get("fmu_dir").and_then(Value::as_str) {
                let rc = extract_rc_thermal_network(&scene, Some(&sol), 4)
                    .map_err(|e| ProtocolOrToolErr::ToolFailed(e.to_string()))?;
                let (xml, c_src) = export_fmi2_model(&scene.title, &rc, Path::new(fmu_dir))
                    .map_err(ProtocolOrToolErr::ToolFailed)?;
                exported["fmu_exported"] = json!({ "xml": xml, "c_source": c_src });
            }
            if let Some(pdf) = args.get("pdf_path").and_then(Value::as_str) {
                let doc = args
                    .get("doc_number")
                    .and_then(Value::as_str)
                    .unwrap_or("KT-2026-001");
                let eng = args
                    .get("engineer_name")
                    .and_then(Value::as_str)
                    .unwrap_or("Thermal Lead");
                export_pdf_report(&scene, &sol, doc, eng, Path::new(pdf))
                    .map_err(ProtocolOrToolErr::ToolFailed)?;
                exported["pdf_exported"] = json!(pdf);
            }
            text_ok(exported)
        }
        unknown => Err(ProtocolOrToolErr::UnknownTool(unknown.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_initialize_and_headless_solver_tools_work() {
        let init = handle_mcp_message(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-06-18" }
        }))
        .unwrap();
        assert_eq!(init["result"]["serverInfo"]["name"], "kthermo");

        let list = handle_mcp_message(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list"
        }))
        .unwrap();
        assert_eq!(list["result"]["tools"].as_array().unwrap().len(), 39);

        let solve = handle_mcp_message(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "solve_3d_thermal",
                "arguments": {
                    "preset": "CpuFinnedHeatsink",
                    "grid_resolution": 20,
                    "enable_cfd": true,
                    "cfd_velocity_m_s": 3.5,
                    "contact_resistance_m2_k_w": 2.5e-5
                }
            }
        }))
        .unwrap();
        assert_eq!(solve["result"]["isError"], false);
        let txt = solve["result"]["content"][0]["text"].as_str().unwrap();
        assert!(txt.contains("t_max_celsius"));
        assert!(txt.contains("pressure_drop_pa"));
        assert!(txt.contains("spec_audit"));
        assert!(txt.contains("probe_readings"));
        assert!(txt.contains("jedec_metrics"));

        let psy = handle_mcp_message(&json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "psychrometric_state",
                "arguments": {
                    "t_db_c": 32.0,
                    "rh_pct": 68.0,
                    "coil_surface_t_c": 11.0
                }
            }
        }))
        .unwrap();
        assert_eq!(psy["result"]["isError"], false);
        let psy_txt = psy["result"]["content"][0]["text"].as_str().unwrap();
        assert!(psy_txt.contains("condensate_kg_h"));

        let sw = handle_mcp_message(&json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "parametric_cycle_sweep",
                "arguments": {
                    "kind": "CombinedCycle",
                    "param": "PressureRatio",
                    "n_steps": 7
                }
            }
        }))
        .unwrap();
        assert_eq!(sw["result"]["isError"], false);
        let sw_txt = sw["result"]["content"][0]["text"].as_str().unwrap();
        assert!(sw_txt.contains("thermal_eff_pct"));

        let bat = handle_mcp_message(&json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "push_battery_coldplate_to_kreate",
                "arguments": {
                    "rows": 2,
                    "cols": 2,
                    "heat_per_cell_w": 12.0,
                    "push_to_kreate": false
                }
            }
        }))
        .unwrap();
        assert_eq!(bat["result"]["isError"], false);
        let bat_txt = bat["result"]["content"][0]["text"].as_str().unwrap();
        assert!(bat_txt.contains("KThermo_Battery_ColdPlate"));
        assert!(bat_txt.contains("t_max_celsius"));

        let conv = handle_mcp_message(&json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "mesh_convergence_study",
                "arguments": {
                    "preset": "CpuFinnedHeatsink",
                    "resolutions": [16, 22, 30]
                }
            }
        }))
        .unwrap();
        assert_eq!(conv["result"]["isError"], false);
        let conv_txt = conv["result"]["content"][0]["text"].as_str().unwrap();
        assert!(conv_txt.contains("gci_fine_pct"));
        assert!(conv_txt.contains("richardson_t_max_c"));

        let audit = handle_mcp_message(&json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "audit_thermal_design",
                "arguments": {
                    "preset": "MultiChipPcb",
                    "target_max_temp_c": 100.0,
                    "grid_resolution": 20
                }
            }
        }))
        .unwrap();
        assert_eq!(audit["result"]["isError"], false);
        let audit_txt = audit["result"]["content"][0]["text"].as_str().unwrap();
        assert!(audit_txt.contains("spec_audit"));
        assert!(audit_txt.contains("min_stress_fos"));

        let doe = handle_mcp_message(&json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "run_doe_matrix",
                "arguments": {
                    "preset": "CpuFinnedHeatsink",
                    "template": "TimSensitivity",
                    "grid_resolution": 18
                }
            }
        }))
        .unwrap();
        assert_eq!(doe["result"]["isError"], false);
        let doe_txt = doe["result"]["content"][0]["text"].as_str().unwrap();
        assert!(doe_txt.contains("is_pareto_optimal"));

        let jedec = handle_mcp_message(&json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "jedec_thermal_report",
                "arguments": {
                    "preset": "MultiChipPcb",
                    "grid_resolution": 20
                }
            }
        }))
        .unwrap();
        assert_eq!(jedec["result"]["isError"], false);
        let jedec_txt = jedec["result"]["content"][0]["text"].as_str().unwrap();
        assert!(jedec_txt.contains("psi_jt_k_w"));
        assert!(jedec_txt.contains("derating_curve"));

        let rc = handle_mcp_message(&json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "extract_rc_thermal_network",
                "arguments": {
                    "preset": "CpuFinnedHeatsink",
                    "n_stages": 4
                }
            }
        }))
        .unwrap();
        assert_eq!(rc["result"]["isError"], false);
        let rc_txt = rc["result"]["content"][0]["text"].as_str().unwrap();
        assert!(rc_txt.contains("_FOSTER"));
        assert!(rc_txt.contains("_CAUER"));

        let vv = handle_mcp_message(&json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "run_vv_benchmarks",
                "arguments": {}
            }
        }))
        .unwrap();
        assert_eq!(vv["result"]["isError"], false);
        let vv_txt = vv["result"]["content"][0]["text"].as_str().unwrap();
        assert!(vv_txt.contains("\"all_passed\": true"));

        let pareto = handle_mcp_message(&json!({
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {
                "name": "run_pareto_optimization",
                "arguments": { "population_size": 24, "generations": 12 }
            }
        }))
        .unwrap();
        assert_eq!(pareto["result"]["isError"], false);
        assert!(pareto["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("pareto_front"));

        let uq = handle_mcp_message(&json!({
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": {
                "name": "run_monte_carlo_uq",
                "arguments": { "n_samples": 400 }
            }
        }))
        .unwrap();
        assert_eq!(uq["result"]["isError"], false);
        assert!(uq["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("pass_probability_pct"));

        let bat_run = handle_mcp_message(&json!({
            "jsonrpc": "2.0",
            "id": 15,
            "method": "tools/call",
            "params": {
                "name": "run_battery_thermal_runaway",
                "arguments": { "n_cells": 5, "barrier_thickness_mm": 2.5, "barrier_k_w_m_k": 0.020 }
            }
        }))
        .unwrap();
        assert_eq!(bat_run["result"]["isError"], false);
        assert!(bat_run["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("propagation_arrested"));

        let topo = handle_mcp_message(&json!({
            "jsonrpc": "2.0",
            "id": 16,
            "method": "tools/call",
            "params": {
                "name": "run_topology_optimization",
                "arguments": { "nx": 8, "ny": 8, "nz": 4 }
            }
        }))
        .unwrap();
        assert_eq!(topo["result"]["isError"], false);
        assert!(topo["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("extracted_triangles"));
    }
}
