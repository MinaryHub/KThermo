//! 3D multi-body heat-transfer solver: orchestration, post-processing and design audit.
//!
//! The discretisation lives in [`crate::thermal_fvm`] (body-fitted finite volumes, Newton
//! iterations, enthalpy-based SDIRK2 time stepping) and the linear solver in [`crate::multigrid`].
//! This module couples them to the channel-flow model, projects the solution onto surface meshes
//! and a uniform display grid, and evaluates stresses, probes and PASS / MARGINAL / FAIL criteria.

use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use glam::{DVec3, Vec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cfd_channel::{
    evaluate_channel_cfd, CfdSliceGeometry, ChannelCfdConfig, ChannelCfdResult,
};
use crate::fluids::FluidKind;
use crate::jedec::SourceHeatPaths;
use crate::materials::SolidMaterial;
use crate::mesh3d::{ThermalScene3D, TriMesh};
use crate::thermal_fvm::{
    check_cancel, ravel, unravel, FlowSlices, HeatRates, LinearSolver, SolveStats, Stencil,
    ThermalField, ThermalFvm, NONE,
};

/// Stefan-Boltzmann constant [W/(m^2·K^4)].
pub const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BodyThermalSummary {
    pub name: String,
    pub material_ko: String,
    pub material_en: String,
    pub t_min_k: f64,
    pub t_mean_k: f64,
    pub t_max_k: f64,
    pub max_service_t_k: f64,
    pub max_thermal_stress_mpa: f64,
    pub yield_mpa: f64,
    pub heat_power_w: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ThermalProbeReading {
    pub name: String,
    pub pos_m: [f32; 3],
    pub t_k: f64,
    pub t_c: f64,
    pub heat_flux_w_m2: f64,
    pub thermal_stress_mpa: f64,
    pub body_name: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AuditVerdict {
    Pass,
    Marginal,
    Fail,
}

impl AuditVerdict {
    pub fn label_ko(self) -> &'static str {
        match self {
            Self::Pass => "PASS (설계 기준 충족)",
            Self::Marginal => "MARGINAL (안전 마진 부족)",
            Self::Fail => "FAIL (설계 한계 초과)",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Marginal => "MARGINAL",
            Self::Fail => "FAIL",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AuditCheckItem {
    pub name_ko: String,
    pub name_en: String,
    pub measured: String,
    pub requirement: String,
    pub verdict: AuditVerdict,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ThermalSpecAudit {
    pub overall: AuditVerdict,
    pub min_temp_margin_c: f64,
    pub min_stress_fos: f64,
    pub checks: Vec<AuditCheckItem>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LineProfilePoint {
    pub coord_mm: f64,
    pub t_c: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MeshConvergencePoint {
    pub grid_resolution: usize,
    pub active_dofs: usize,
    pub t_max_c: f64,
    pub t_min_c: f64,
    pub r_theta_ja_k_w: Option<f64>,
    pub energy_balance_err_pct: f64,
    pub solve_time_ms: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MeshConvergenceStudy {
    pub points: Vec<MeshConvergencePoint>,
    /// Richardson-extrapolated asymptotic `T_max` [°C] (grid spacing `h -> 0`).
    pub richardson_t_max_c: f64,
    /// ASME V&V 20 Fine-Grid Convergence Index (GCI_fine) [%].
    pub gci_fine_pct: f64,
    pub converged: bool,
    pub summary_ko: String,
    pub summary_en: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransientStepRecord {
    pub time_s: f64,
    pub t_min_k: f64,
    pub t_mean_k: f64,
    pub t_max_k: f64,
    /// Instantaneous total heat input [W] at this time step (reflects pulsed / PWM schedules).
    #[serde(default)]
    pub heat_in_w: f64,
    /// Combined scene vertex temperatures [K] at this frame for timeline playback.
    pub vertex_temps_k: Vec<f32>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct FluxStreamPoint {
    pub pos: [f32; 3],
    pub flux_w_m2: f32,
    pub temp_k: f32,
    /// Normalized arc-length coordinate `0.0..=1.0` from hot heat source to cooled sink.
    pub arc_norm: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeatFluxStreamline {
    pub points: Vec<FluxStreamPoint>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ThermalSolution3D {
    pub dims: [usize; 3],
    pub grid_min: [f32; 3],
    pub grid_max: [f32; 3],
    pub cell_size: [f32; 3],
    /// Temperature [K] on the uniform display grid (`NaN` for fluid/air cells outside solid bodies).
    pub grid_temps_k: Vec<f32>,
    /// Combined renderable mesh of all bodies.
    pub combined_mesh: TriMesh,
    /// Per-vertex steady/final temperature [K] on `combined_mesh`.
    pub vertex_temps_k: Vec<f32>,
    /// Per-vertex heat-flux magnitude `|q''|` [W/m^2].
    pub vertex_flux_w_m2: Vec<f32>,
    /// Per-vertex thermo-elastic von Mises stress [MPa].
    pub vertex_stress_mpa: Vec<f32>,
    /// Sampled 3D interior heat-flux arrows `(origin, q_vec_w_m2)` for vector overlay.
    pub flux_vectors: Vec<([f32; 3], [f32; 3])>,
    /// Continuous RK2-integrated 3D heat-flux streamlines (`q'' = -k grad T`) from heat sources to sinks.
    #[serde(default)]
    pub flux_streamlines: Vec<HeatFluxStreamline>,
    pub t_min_k: f64,
    pub t_mean_k: f64,
    pub t_max_k: f64,
    pub hotspot_pos: [f32; 3],
    pub total_heat_in_w: f64,
    pub q_convection_out_w: f64,
    pub q_radiation_out_w: f64,
    /// Heat absorbed by fixed-temperature bodies and faces (cold plates) [W].
    #[serde(default)]
    pub q_fixed_out_w: f64,
    pub energy_balance_rel_err: f64,
    /// Effective junction-to-ambient thermal resistance `(T_max - T_amb) / Q_in` [K/W], where
    /// `Q_in` is the generated heat plus prescribed face fluxes.
    pub r_theta_ja_k_w: Option<f64>,
    pub max_thermal_stress_mpa: f64,
    pub linear_iterations: usize,
    pub nonlinear_iterations: usize,
    pub final_residual: f64,
    pub residual_history: Vec<f64>,
    pub body_summaries: Vec<BodyThermalSummary>,
    pub transient_frames: Vec<TransientStepRecord>,
    /// Conjugate channel CFD result when `scene.cfd.enabled` is true.
    pub cfd_result: Option<ChannelCfdResult>,
    /// Virtual thermocouple probe readings sampled from the 3D field.
    #[serde(default)]
    pub probe_readings: Vec<ThermalProbeReading>,
    /// Automated industrial design criteria audit (PASS / MARGINAL / FAIL).
    pub spec_audit: ThermalSpecAudit,
    /// IEC 60747-15 / JEDEC JESD51 thermal resistance & Psi_JT characterization metrics.
    #[serde(default)]
    pub jedec_metrics: Option<crate::jedec::JedecThermalMetrics>,
    pub diagnosis_ko: String,
    pub diagnosis_en: String,
    /// Cells per axis of the body-fitted grid the equations were solved on (`dims` describes the
    /// uniform display grid).
    #[serde(default)]
    pub solver_dims: [usize; 3],
    /// Number of solid cells of the solver grid.
    #[serde(default)]
    pub solver_cells: usize,
    /// Full-resolution solution for point sampling; absent after deserialisation.
    #[serde(skip)]
    pub(crate) field: Option<Arc<ThermalField>>,
}

fn to_dvec3(p: [f32; 3]) -> DVec3 {
    Vec3::from_array(p).as_dvec3()
}

/// `(min, max, sum)`.
fn extrema(t: &[f64]) -> (f64, f64, f64) {
    t.iter().fold(
        (f64::INFINITY, f64::NEG_INFINITY, 0.0),
        |(lo, hi, sum), &v| (lo.min(v), hi.max(v), sum + v),
    )
}

/// Partially constrained thermo-elastic stress indicator `0.35 E alpha |T - T_ref| / (1 - nu)` [MPa].
fn thermal_stress_mpa(mat: &SolidMaterial, t_k: f64, t_ref_k: f64) -> f64 {
    (mat.youngs_gpa * 1e3) * mat.cte_1_k * (t_k - t_ref_k).abs() * 0.35
        / (1.0 - mat.poisson).max(0.2)
}

/// Cells and cell size of the uniform display grid.
fn display_grid(scene: &ThermalScene3D) -> ([usize; 3], [f32; 3]) {
    let (b_min, b_max) = scene.bounds();
    let span: [f32; 3] = std::array::from_fn(|a| (b_max[a] - b_min[a]).max(1e-4));
    let max_span = span[0].max(span[1]).max(span[2]);
    let n_max = scene.grid_resolution.clamp(14, 104);
    let dims = std::array::from_fn(|a| {
        ((span[a] / max_span * n_max as f32).round() as usize).clamp(8, n_max)
    });
    (dims, std::array::from_fn(|a| span[a] / dims[a] as f32))
}

/// Channel cross-sections taken from the body-fitted grid, so that fins thinner than a display cell
/// still have their true blockage and wetted perimeter. Slices along the flow stay uniform.
fn channel_geometry(
    fvm: &ThermalFvm<'_>,
    scene: &ThermalScene3D,
    b_min: [f32; 3],
    cell_size: [f32; 3],
    dims: [usize; 3],
) -> CfdSliceGeometry {
    let (along, across) = if scene.cfd.axis.is_y_axis() {
        (1, 0)
    } else {
        (0, 1)
    };
    let ds = cell_size[along] as f64;
    let faces = &fvm.axes[along].faces;
    let layer_at: Vec<usize> = (0..dims[along])
        .map(|s| {
            let x = b_min[along] as f64 + (s as f64 + 0.5) * ds;
            let above = faces.partition_point(|&f| f <= x);
            above.clamp(1, faces.len() - 1) - 1
        })
        .collect();
    CfdSliceGeometry::from_cross_sections(
        dims[along],
        ds,
        &fvm.axes[across].widths,
        &fvm.axes[2].widths,
        &scene.cfd,
        |s, it, iz| {
            let mut c = [0, 0, iz];
            c[along] = layer_at[s];
            c[across] = it;
            fvm.active_of_cell[ravel(c, fvm.dims)] == NONE
        },
    )
}

/// Pressure loss of the scene's flow channel as a function of the air speed.
pub(crate) struct ChannelImpedance {
    geom: CfdSliceGeometry,
    cfg: ChannelCfdConfig,
}

impl ChannelImpedance {
    pub fn new(scene: &ThermalScene3D, fluid: FluidKind) -> anyhow::Result<Self> {
        let fvm = ThermalFvm::new(scene, false)?;
        let (dims, cell_size) = display_grid(scene);
        let geom = channel_geometry(&fvm, scene, scene.bounds().0, cell_size, dims);
        let cfg = ChannelCfdConfig {
            enabled: true,
            fluid,
            ..scene.cfd.clone()
        };
        Ok(Self { geom, cfg })
    }

    /// Duct cross-section in front of the solids [m^2]; the inlet velocity refers to it.
    pub fn frontal_area_m2(&self) -> f64 {
        self.geom.frontal_area_m2
    }

    /// Pressure loss [Pa] at a volume flow [m^3/s] of coolant at its inlet temperature.
    pub fn pressure_drop_pa(&self, flow_m3_s: f64) -> f64 {
        // The channel model accepts approach velocities from 0.05 to 80 m/s: laminar below, where the
        // loss is proportional to the flow, and quadratic above.
        let u = (flow_m3_s / self.geom.frontal_area_m2).max(0.0);
        let at = u.clamp(0.05, 80.0);
        let cfg = ChannelCfdConfig {
            inlet_velocity_m_s: at,
            ..self.cfg.clone()
        };
        let dp = evaluate_channel_cfd(
            &self.geom,
            &cfg,
            &[],
            &[],
            [0; 3],
            [0.0; 3],
            [0.0; 3],
            false,
        )
        .pressure_drop_pa;
        let ratio = u / at;
        dp * if ratio > 1.0 { ratio * ratio } else { ratio }
    }
}

/// Response of the hottest point after all heat sources are switched on at once.
#[derive(Clone, Debug)]
pub(crate) struct PowerStepResponse {
    /// `(time [s], temperature rise [K])`; the time grows geometrically until the rise is complete.
    pub samples: Vec<(f64, f64)>,
    /// Final temperature rise [K].
    pub steady_rise_k: f64,
    /// Heat switched on [W].
    pub power_w: f64,
}

/// Heats the scene from its state without power to its steady state with constant full power.
pub(crate) fn power_step_response(
    scene: &ThermalScene3D,
    cancel: Option<&AtomicBool>,
) -> anyhow::Result<PowerStepResponse> {
    let mut fvm = ThermalFvm::new(scene, true)?;
    let on = vec![1.0_f64; scene.bodies.len()];
    let off = vec![0.0_f64; scene.bodies.len()];
    let power_w: f64 = scene
        .bodies
        .iter()
        .filter(|b| b.fixed_temperature_k.is_none())
        .map(|b| b.heat_power_w)
        .sum();
    if power_w <= 0.0 {
        anyhow::bail!(
            "발열 부품이 없어 스텝 응답을 계산할 수 없습니다 / No heat source for a power step"
        );
    }

    let (dims, cell_size) = display_grid(scene);
    let b_min = scene.bounds().0;
    let geom = scene
        .cfd
        .enabled
        .then(|| channel_geometry(&fvm, scene, b_min, cell_size, dims));
    if let Some(geom) = &geom {
        fvm.slice_of_active = slice_map(&fvm, geom, scene, b_min, cell_size, dims);
    }
    let channel = |geom: &CfdSliceGeometry, q: &[f64]| -> (Vec<f64>, Vec<f64>) {
        evaluate_channel_cfd(geom, &scene.cfd, q, &[], [0; 3], [0.0; 3], [0.0; 3], false)
            .slices
            .iter()
            .map(|s| (s.h_local_w_m2_k, s.t_fluid_k))
            .unzip()
    };
    let cold_flow = geom.as_ref().map(|g| channel(g, &vec![0.0; g.n_slices]));
    let mut linear = LinearSolver::default();
    let mut stats = SolveStats::default();

    let mut steady = |load: &[f64]| -> anyhow::Result<Vec<f64>> {
        let mut t = fvm.initial_temperatures();
        let mut flow = cold_flow.clone();
        for outer in 1..=60 {
            check_cancel(cancel)?;
            let slices = flow.as_ref().map(|(h, t)| FlowSlices { h, t });
            let mut delta =
                fvm.steady_iteration(&mut t, load, slices, &mut linear, cancel, &mut stats)?;
            if let (Some(g), Some(f)) = (&geom, flow.as_mut()) {
                let next = channel(g, &fvm.slice_heat(&t, FlowSlices { h: &f.0, t: &f.1 }));
                for (old, new) in f.1.iter_mut().zip(&next.1) {
                    let relaxed = 0.72 * new + 0.28 * *old;
                    delta = delta.max((relaxed - *old).abs());
                    *old = relaxed;
                }
                f.0 = next.0;
            }
            if outer >= 2 && delta < 1e-4 {
                break;
            }
        }
        Ok(t)
    };
    let cold = steady(&off)?;
    let hot = steady(&on)?;
    let (junction, steady_rise_k) = hot
        .iter()
        .zip(&cold)
        .map(|(h, c)| h - c)
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((0, 0.0));
    if steady_rise_k <= 1e-9 {
        anyhow::bail!(
            "발열에 의한 온도 상승이 없습니다 / The heat sources do not raise the temperature"
        );
    }

    // Start well below the diffusion time of the cell at the junction.
    const GROWTH: f64 = 1.3;
    let mut dt = fvm.diffusion_time(junction, hot[junction]) * 0.5;
    let mut t = cold.clone();
    let mut h = fvm.enthalpies(&t);
    let mut flow = cold_flow;
    let (mut time, mut samples) = (0.0, Vec::new());
    for step in 0..160 {
        check_cancel(cancel)?;
        let slices = flow.as_ref().map(|(h, t)| FlowSlices { h, t });
        fvm.time_step(
            &mut t,
            &mut h,
            dt,
            step == 0,
            &on,
            slices,
            &mut linear,
            cancel,
            &mut stats,
        )?;
        if let (Some(g), Some(f)) = (&geom, flow.as_mut()) {
            *f = channel(g, &fvm.slice_heat(&t, FlowSlices { h: &f.0, t: &f.1 }));
        }
        time += dt;
        let rise = t[junction] - cold[junction];
        samples.push((time, rise));
        if rise >= steady_rise_k * 0.998 {
            break;
        }
        dt *= GROWTH;
    }
    Ok(PowerStepResponse {
        samples,
        steady_rise_k,
        power_w,
    })
}

/// Surface temperatures and heat paths of heat source `body`, taken from the solved field.
fn source_heat_paths(
    fvm: &ThermalFvm<'_>,
    field: &ThermalField,
    side_fluxes: &[[f64; 6]],
    scene: &ThermalScene3D,
    body: usize,
) -> SourceHeatPaths {
    let (side_heat_w, below) = fvm.body_heat_paths(body, side_fluxes);
    let (lo, hi) = scene.bodies[body].mesh.bounds();
    let (lo, hi) = (to_dvec3(lo), to_dvec3(hi));
    let mid = 0.5 * (lo + hi);
    // Temperature of `b` at `p`, if `b` really is there
    let at = |p: DVec3, b: usize, reach: f64| -> Option<f64> {
        field.cell_at(p, Some(b as u32), reach)?;
        Some(field.eval(&field.stencil(p, b as u32, reach)?))
    };
    let size = (hi - lo).max_element();
    // Board temperature 1 mm outside the package edge, next to the middle of each side.
    let gap = 1e-3;
    let around = |b: usize| -> Option<f64> {
        let found: Vec<f64> = [
            DVec3::new(hi.x + gap, mid.y, lo.z),
            DVec3::new(lo.x - gap, mid.y, lo.z),
            DVec3::new(mid.x, hi.y + gap, lo.z),
            DVec3::new(mid.x, lo.y - gap, lo.z),
        ]
        .into_iter()
        .filter_map(|p| at(p, b, 0.25 * gap))
        .collect();
        (!found.is_empty()).then(|| found.iter().sum::<f64>() / found.len() as f64)
    };
    let under = DVec3::new(mid.x, mid.y, lo.z);
    let t_board_k = below
        .and_then(|b| around(b).or_else(|| at(under, b, size)))
        .or_else(|| at(under, body, size));
    SourceHeatPaths {
        body,
        side_heat_w,
        t_case_top_k: at(DVec3::new(mid.x, mid.y, hi.z), body, size),
        t_board_k,
    }
}

/// Flow slice of every active cell.
fn slice_map(
    fvm: &ThermalFvm<'_>,
    geom: &CfdSliceGeometry,
    scene: &ThermalScene3D,
    b_min: [f32; 3],
    cell_size: [f32; 3],
    dims: [usize; 3],
) -> Vec<u32> {
    (0..fvm.n_active())
        .map(|i| {
            let c = fvm.center(i);
            let at = |a: usize| {
                (((c[a] as f32 - b_min[a]) / cell_size[a]).max(0.0) as usize).min(dims[a] - 1)
            };
            geom.stream_index(at(0), at(1), scene.cfd.axis) as u32
        })
        .collect()
}

/// Solves the 3D steady-state or transient multi-body heat transfer & thermo-elastic problem.
pub fn solve_thermal_3d(scene: &ThermalScene3D) -> anyhow::Result<ThermalSolution3D> {
    solve_thermal_3d_with_progress(scene, None, &|_, _| {})
}

/// Solves the 3D thermal problem with cooperative cancellation (`cancel`) and live progress updates `(0..=100, stage_label)`.
pub fn solve_thermal_3d_with_progress(
    scene: &ThermalScene3D,
    cancel: Option<&AtomicBool>,
    on_progress: &(dyn Fn(u8, &str) + Sync),
) -> anyhow::Result<ThermalSolution3D> {
    check_cancel(cancel)?;
    on_progress(5, "격자 생성 및 CAD 고속 복셀화 중...");

    let transient = scene.transient_duration_s > 1e-4;
    let mut fvm = ThermalFvm::new(scene, !transient)?;
    let n_dof = fvm.n_active();
    let t_amb = scene.t_ambient_k.max(50.0);

    // Uniform display grid shared by exports, slices, isosurfaces and the channel-flow model. The
    // equations are solved on the finer body-fitted grid inside `fvm`.
    let (b_min, b_max) = scene.bounds();
    let (dims, cell_size) = display_grid(scene);
    let n_max = scene.grid_resolution.clamp(14, 104);
    let display = fvm.display_cells(b_min, cell_size, dims);
    let display_body: Vec<Option<usize>> = display
        .iter()
        .map(|&a| (a != NONE).then(|| fvm.body_of_active[a as usize] as usize))
        .collect();

    // Combined surface mesh, so transient frames can be projected onto its vertices.
    let mut combined_mesh = TriMesh::new();
    let mut vertex_body_idx: Vec<usize> = Vec::new();
    for (bi, body) in scene.bodies.iter().enumerate() {
        vertex_body_idx.extend(std::iter::repeat_n(bi, body.mesh.positions.len()));
        combined_mesh.append(&body.mesh);
    }

    // Optional conjugate channel flow: per-slice film coefficient and fluid temperature.
    let cfd_geom = scene
        .cfd
        .enabled
        .then(|| channel_geometry(&fvm, scene, b_min, cell_size, dims));
    let run_channel = |geom: &CfdSliceGeometry, q: &[f64], arrows: bool| {
        evaluate_channel_cfd(
            geom,
            &scene.cfd,
            q,
            &display_body,
            dims,
            b_min,
            cell_size,
            arrows,
        )
    };
    let mut slices: Option<(Vec<f64>, Vec<f64>)> = None;
    if let Some(ref geom) = cfd_geom {
        fvm.slice_of_active = slice_map(&fvm, geom, scene, b_min, cell_size, dims);
        let init = run_channel(geom, &vec![0.0; geom.n_slices], false);
        slices = Some((
            init.slices.iter().map(|s| s.h_local_w_m2_k).collect(),
            init.slices.iter().map(|s| s.t_fluid_k).collect(),
        ));
    }
    fn flow_of(s: &Option<(Vec<f64>, Vec<f64>)>) -> Option<FlowSlices<'_>> {
        s.as_ref().map(|(h, t)| FlowSlices { h, t })
    }

    let mut t_dof = fvm.initial_temperatures();
    let mut stats = SolveStats {
        converged: true,
        ..Default::default()
    };
    let mut linear = LinearSolver::default();
    let mut transient_frames = Vec::new();
    let mut transient_balance = None;
    let full_load = vec![1.0_f64; scene.bodies.len()];

    let field_at = |t: &[f64], flow: Option<FlowSlices<'_>>| {
        let slopes = fvm.side_slopes(t, &fvm.side_fluxes(t, flow));
        ThermalField::new(&fvm, t, slopes)
    };
    // Vertices of imported meshes can lie slightly off the voxelised body.
    let reach = cell_size.iter().map(|&d| d as f64).fold(0.0, f64::max) * 2.0;
    let stencils: Vec<Option<Stencil>> = {
        let field = field_at(&t_dof, flow_of(&slices));
        combined_mesh
            .positions
            .par_iter()
            .zip(&vertex_body_idx)
            .map(|(p, &b)| field.stencil(to_dvec3(*p), b as u32, reach))
            .collect()
    };
    let vertex_temps = |field: &ThermalField| -> Vec<f32> {
        stencils
            .par_iter()
            .zip(&vertex_body_idx)
            .map(|(s, &b)| {
                scene.bodies[b]
                    .fixed_temperature_k
                    .or_else(|| s.as_ref().map(|s| field.eval(s)))
                    .unwrap_or(t_amb) as f32
            })
            .collect()
    };

    if transient {
        // The requested step is honoured up to `MAX_STEPS`; beyond that it is stretched so that the
        // whole requested duration is always simulated.
        const MAX_STEPS: usize = 600;
        let duration = scene.transient_duration_s;
        let n_steps = ((duration / scene.transient_dt_s.max(1e-3) - 1e-6).ceil() as usize)
            .clamp(2, MAX_STEPS);
        let dt = duration / n_steps as f64;
        let stride = n_steps.div_ceil(40);
        let heat_at = |time: f64| -> f64 {
            scene
                .bodies
                .iter()
                .filter(|b| b.fixed_temperature_k.is_none())
                .map(|b| b.heat_power_w * b.load_profile.scale_at(time))
                .sum()
        };
        let record = |time_s: f64, t: &[f64], flow: Option<FlowSlices<'_>>| {
            let (t_min_k, t_max_k, sum) = extrema(t);
            TransientStepRecord {
                time_s,
                t_min_k,
                t_mean_k: sum / n_dof as f64,
                t_max_k,
                heat_in_w: heat_at(time_s),
                vertex_temps_k: vertex_temps(&field_at(t, flow)),
            }
        };
        transient_frames.push(record(0.0, &t_dof, flow_of(&slices)));

        let h_start = fvm.enthalpies(&t_dof);
        let mut h = h_start.clone();
        let mut exchanged = HeatRates::default();
        for step in 1..=n_steps {
            check_cancel(cancel)?;
            let pct = 20 + ((step * 68) / n_steps).min(68) as u8;
            on_progress(pct, &format!("과도 열해석 스텝 {step}/{n_steps}..."));
            let (t0, t1) = ((step - 1) as f64 * dt, step as f64 * dt);
            let load: Vec<f64> = scene
                .bodies
                .iter()
                .map(|b| b.load_profile.mean_scale(t0, t1))
                .collect();
            let heat = fvm.time_step(
                &mut t_dof,
                &mut h,
                dt,
                step == 1,
                &load,
                flow_of(&slices),
                &mut linear,
                cancel,
                &mut stats,
            )?;
            exchanged = exchanged.merged(heat);

            if let (Some(geom), Some(s)) = (&cfd_geom, slices.as_mut()) {
                let q = fvm.slice_heat(&t_dof, FlowSlices { h: &s.0, t: &s.1 });
                for (i, sl) in run_channel(geom, &q, false).slices.iter().enumerate() {
                    s.0[i] = sl.h_local_w_m2_k;
                    s.1[i] = sl.t_fluid_k;
                }
            }
            if step % stride == 0 || step == n_steps {
                transient_frames.push(record(t1, &t_dof, flow_of(&slices)));
            }
        }
        let stored = fvm.stored_heat(&h_start, &h);
        let scale = exchanged.throughput().max(stored.abs()).max(1e-6);
        transient_balance = Some((stored - exchanged.net_in()).abs() / scale);
    } else {
        const MAX_OUTER: usize = 60;
        stats.converged = false;
        for outer in 1..=MAX_OUTER {
            check_cancel(cancel)?;
            let pct = 22 + (62 * outer / (outer + 3)) as u8;
            on_progress(pct, &format!("3D FVM 비선형 수렴 계산 ({outer})..."));
            let mut delta = fvm.steady_iteration(
                &mut t_dof,
                &full_load,
                flow_of(&slices),
                &mut linear,
                cancel,
                &mut stats,
            )?;
            if let (Some(geom), Some(s)) = (&cfd_geom, slices.as_mut()) {
                let q = fvm.slice_heat(&t_dof, FlowSlices { h: &s.0, t: &s.1 });
                for (i, sl) in run_channel(geom, &q, false).slices.iter().enumerate() {
                    let next = 0.72 * sl.t_fluid_k + 0.28 * s.1[i];
                    delta = delta.max((next - s.1[i]).abs());
                    s.0[i] = sl.h_local_w_m2_k;
                    s.1[i] = next;
                }
            }
            if outer >= 2 && delta < 1e-4 {
                stats.converged = true;
                break;
            }
        }
    }

    let flow = flow_of(&slices);
    let cfd_result = match (&cfd_geom, flow) {
        (Some(geom), Some(f)) => Some(run_channel(geom, &fvm.slice_heat(&t_dof, f), true)),
        _ => None,
    };

    // Dense display-grid temperatures, extrema and global energy balance
    let grid_temps_k: Vec<f32> = display
        .iter()
        .map(|&a| {
            if a == NONE {
                f32::NAN
            } else {
                t_dof[a as usize] as f32
            }
        })
        .collect();
    let (t_min, t_max, t_sum) = extrema(&t_dof);
    let t_mean = {
        let (num, den) = (0..n_dof).fold((0.0, 0.0), |(num, den), i| {
            let v = fvm.cell_volume(i);
            (num + v * t_dof[i], den + v)
        });
        if den > 0.0 {
            num / den
        } else {
            t_sum / n_dof as f64
        }
    };
    let hotspot_pos = t_dof
        .iter()
        .position(|&t| t == t_max)
        .map_or([0.0; 3], |i| fvm.center(i).as_vec3().to_array());

    let rates = fvm.heat_rates(&t_dof, &full_load, flow);
    let (q_conv_out, q_rad_out) = (rates.convection_out, rates.radiation_out);
    let q_in_total = rates.source;
    let energy_err = transient_balance
        .unwrap_or_else(|| rates.net_in().abs() / rates.throughput().max(1e-6))
        .min(1.0);

    // Heat-flux vectors: mean of the solved fluxes through opposite cell sides
    let side_fluxes = fvm.side_fluxes(&t_dof, flow);
    let dof_flux_vec: Vec<[f32; 3]> = side_fluxes
        .iter()
        .map(|f| std::array::from_fn(|a| (0.5 * (f[2 * a] + f[2 * a + 1])) as f32))
        .collect();
    let cell_flux_mag: Vec<f32> = dof_flux_vec
        .iter()
        .map(|q| Vec3::from_array(*q).length())
        .collect();
    let field = ThermalField::new(&fvm, &t_dof, fvm.side_slopes(&t_dof, &side_fluxes));
    let source_paths = crate::jedec::primary_source(scene, |b| fvm.has_cells(b))
        .map(|b| source_heat_paths(&fvm, &field, &side_fluxes, scene, b));

    let mut flux_vectors = Vec::new();
    let vec_stride = (n_max / 10).max(2);
    for (g, &a) in display.iter().enumerate() {
        let c = unravel(g, dims);
        if a == NONE || c.iter().any(|i| i % vec_stride != 1) || cell_flux_mag[a as usize] <= 1.0 {
            continue;
        }
        flux_vectors.push((
            std::array::from_fn(|k| b_min[k] + (c[k] as f32 + 0.5) * cell_size[k]),
            dof_flux_vec[a as usize],
        ));
    }

    // Per-body summaries & thermo-elastic stress
    let mut body_t_min = vec![f64::INFINITY; scene.bodies.len()];
    let mut body_t_max = vec![f64::NEG_INFINITY; scene.bodies.len()];
    let mut body_t_sum = vec![0.0f64; scene.bodies.len()];
    let mut body_volume = vec![0.0f64; scene.bodies.len()];
    let mut body_max_stress = vec![0.0f64; scene.bodies.len()];
    let mut max_thermal_stress_mpa = 0.0f64;

    for (dof, &tk) in t_dof.iter().enumerate() {
        let bi = fvm.body_of_active[dof] as usize;
        let volume = fvm.cell_volume(dof);
        body_volume[bi] += volume;
        body_t_min[bi] = body_t_min[bi].min(tk);
        body_t_max[bi] = body_t_max[bi].max(tk);
        body_t_sum[bi] += volume * tk;
        let mat = &fvm.materials[bi];
        let sigma_mpa = thermal_stress_mpa(mat, tk, t_amb);
        body_max_stress[bi] = body_max_stress[bi].max(sigma_mpa);
        max_thermal_stress_mpa = max_thermal_stress_mpa.max(sigma_mpa);
    }

    let body_summaries: Vec<BodyThermalSummary> = scene
        .bodies
        .iter()
        .enumerate()
        .map(|(bi, b)| {
            let mat = &fvm.materials[bi];
            // A body without cells of its own reports the field at its centre.
            let fallback = || {
                let (mn, mx) = b.mesh.bounds();
                field
                    .sample(0.5 * (to_dvec3(mn) + to_dvec3(mx)), reach)
                    .unwrap_or(t_amb)
            };
            BodyThermalSummary {
                name: b.name.clone(),
                material_ko: mat.name_ko.clone(),
                material_en: mat.name_en.clone(),
                t_min_k: if body_t_min[bi].is_finite() {
                    body_t_min[bi]
                } else {
                    fallback()
                },
                t_mean_k: if body_volume[bi] > 0.0 {
                    body_t_sum[bi] / body_volume[bi]
                } else {
                    fallback()
                },
                t_max_k: if body_t_max[bi].is_finite() {
                    body_t_max[bi]
                } else {
                    fallback()
                },
                max_service_t_k: mat.max_service_t_k,
                max_thermal_stress_mpa: body_max_stress[bi],
                yield_mpa: mat.yield_mpa,
                heat_power_w: b.heat_power_w,
            }
        })
        .collect();

    check_cancel(cancel)?;
    on_progress(90, "표면 온도·열유속·열응력 및 규격 진단 후처리 중...");

    // Project onto every surface vertex
    let vertex_temps_k = vertex_temps(&field);
    let vertex_flux_w_m2: Vec<f32> = stencils
        .iter()
        .map(|s| s.as_ref().map_or(0.0, |s| s.average(|a| cell_flux_mag[a])))
        .collect();
    let vertex_stress_mpa: Vec<f32> = vertex_temps_k
        .iter()
        .zip(&vertex_body_idx)
        .map(|(&tk, &bi)| thermal_stress_mpa(&fvm.materials[bi], tk as f64, t_amb) as f32)
        .collect();

    let r_theta = if q_in_total > 0.05 {
        Some((t_max - scene.coolant_reference_k()) / q_in_total)
    } else {
        None
    };

    let over_temp_body = body_summaries
        .iter()
        .find(|s| s.t_max_k > s.max_service_t_k);
    let mut diagnosis_ko = if let Some(warn) = over_temp_body {
        format!(
            "경고: '{}' 부품의 최고온도({:.1}°C)가 재질 허용한계({:.1}°C)를 초과했습니다! 풍속 상향, 구리 히트스프레더 적용 또는 방열 면적 확장이 필요합니다.",
            warn.name,
            warn.t_max_k - 273.15,
            warn.max_service_t_k - 273.15
        )
    } else {
        let r_txt = r_theta
            .map(|r| format!(" | 열저항 {:.3} K/W", r))
            .unwrap_or_default();
        format!(
            "안전: 최고온도 {:.1}°C (최저 {:.1}°C, 평균 {:.1}°C){} | 대류 방열 {:.1}W, 복사 방열 {:.1}W (모든 부품 허용온도 이내)",
            t_max - 273.15,
            t_min - 273.15,
            t_mean - 273.15,
            r_txt,
            q_conv_out,
            q_rad_out
        )
    };
    let mut diagnosis_en = format!(
        "Peak {:.1}°C (Min {:.1}°C, Mean {:.1}°C) | Q_conv {:.1}W, Q_rad {:.1}W | DOFs: {}",
        t_max - 273.15,
        t_min - 273.15,
        t_mean - 273.15,
        q_conv_out,
        q_rad_out,
        n_dof
    );
    if !fvm.unresolved_bodies.is_empty() {
        let names: Vec<&str> = fvm
            .unresolved_bodies
            .iter()
            .map(|&b| scene.bodies[b].name.as_str())
            .collect();
        let names = names.join(", ");
        diagnosis_ko.push_str(&format!(
            " | 주의: 다른 부품에 가려지거나 너무 작아 격자에 잡히지 않은 부품: {names} (발열은 가장 가까운 셀에 반영, 격자 해상도를 높여 확인하세요)"
        ));
        diagnosis_en.push_str(&format!(
            " | Note: bodies without grid cells (hidden inside another body or too small): {names}; their heat goes to the nearest cell"
        ));
    }

    // Evaluate named virtual thermocouple probes (or auto-probe at Hotspot if none configured)
    let mut probe_readings = Vec::new();
    let eval_probe = |name: String, pos: [f32; 3]| -> ThermalProbeReading {
        let pt = to_dvec3(pos);
        // Prefer the solid at the probe; otherwise the closest one within a few display cells.
        let cell = field
            .cell_at(pt, None, 2.0 * reach)
            .map_or(0, |a| a as usize);
        let bi_hit = fvm.body_of_active[cell] as usize;
        let tk = field.sample(pt, 2.0 * reach).unwrap_or(t_dof[cell]);
        let qm = cell_flux_mag[cell] as f64;
        let sigma = thermal_stress_mpa(&fvm.materials[bi_hit], tk, t_amb);
        ThermalProbeReading {
            name,
            pos_m: pos,
            t_k: tk,
            t_c: tk - 273.15,
            heat_flux_w_m2: qm,
            thermal_stress_mpa: sigma,
            body_name: scene.bodies[bi_hit].name.clone(),
        }
    };
    if scene.probes.is_empty() {
        probe_readings.push(eval_probe("Hotspot_Peak".into(), hotspot_pos));
    } else {
        for pr in &scene.probes {
            probe_readings.push(eval_probe(pr.name.clone(), pr.pos_m));
        }
    }

    // Automated Engineering Design Specification Audit (PASS / MARGINAL / FAIL)
    let mut checks = Vec::new();
    let mut min_temp_margin_c = f64::INFINITY;
    let mut worst_temp_body = String::new();
    for bs in &body_summaries {
        let limit_c = scene
            .criteria
            .target_max_temp_c
            .map(|tgt| tgt.min(bs.max_service_t_k - 273.15))
            .unwrap_or(bs.max_service_t_k - 273.15);
        let margin = limit_c - (bs.t_max_k - 273.15);
        if margin < min_temp_margin_c {
            min_temp_margin_c = margin;
            worst_temp_body = bs.name.clone();
        }
    }
    if !min_temp_margin_c.is_finite() {
        min_temp_margin_c = 100.0;
    }
    let temp_verdict = if min_temp_margin_c < 0.0 {
        AuditVerdict::Fail
    } else if min_temp_margin_c < scene.criteria.min_temp_margin_c {
        AuditVerdict::Marginal
    } else {
        AuditVerdict::Pass
    };
    checks.push(AuditCheckItem {
        name_ko: format!("온도 한계 & 안전 마진 ({worst_temp_body})"),
        name_en: format!("Peak Temp & Margin ({worst_temp_body})"),
        measured: format!(
            "T_max={:.1}°C (여유 {:+.1}°C)",
            t_max - 273.15,
            min_temp_margin_c
        ),
        requirement: format!("여유 ≥ {:.1}°C", scene.criteria.min_temp_margin_c),
        verdict: temp_verdict,
    });

    let mut min_stress_fos = f64::INFINITY;
    let mut worst_stress_body = String::new();
    for bs in &body_summaries {
        if bs.max_thermal_stress_mpa > 1e-3 && bs.yield_mpa > 1e-3 {
            let fos = bs.yield_mpa / bs.max_thermal_stress_mpa;
            if fos < min_stress_fos {
                min_stress_fos = fos;
                worst_stress_body = bs.name.clone();
            }
        }
    }
    if !min_stress_fos.is_finite() {
        min_stress_fos = 99.9;
    }
    let stress_verdict = if min_stress_fos < 1.0 {
        AuditVerdict::Fail
    } else if min_stress_fos < scene.criteria.min_stress_fos {
        AuditVerdict::Marginal
    } else {
        AuditVerdict::Pass
    };
    checks.push(AuditCheckItem {
        name_ko: format!("열응력 안전율 FoS ({worst_stress_body})"),
        name_en: format!("Thermal Stress FoS ({worst_stress_body})"),
        measured: format!(
            "FoS={:.2} (σ_max={:.1} MPa)",
            min_stress_fos.min(99.9),
            max_thermal_stress_mpa
        ),
        requirement: format!("FoS ≥ {:.2}", scene.criteria.min_stress_fos),
        verdict: stress_verdict,
    });

    if let (Some(max_dp), Some(ref cfd)) = (scene.criteria.max_pressure_drop_pa, &cfd_result) {
        let dp_verdict = if cfd.pressure_drop_pa > max_dp {
            AuditVerdict::Fail
        } else if cfd.pressure_drop_pa > max_dp * 0.85 {
            AuditVerdict::Marginal
        } else {
            AuditVerdict::Pass
        };
        checks.push(AuditCheckItem {
            name_ko: "CFD 압력강하 상한".into(),
            name_en: "CFD Pressure Drop Limit".into(),
            measured: format!("{:.1} Pa", cfd.pressure_drop_pa),
            requirement: format!("≤ {:.1} Pa", max_dp),
            verdict: dp_verdict,
        });
    }

    for (bi, b) in scene.bodies.iter().enumerate() {
        let mat = b.effective_material();
        if let Some(bs) = body_summaries.get(bi) {
            if mat.is_two_phase_vapor_device() {
                let dryout_c = mat.max_service_t_k - 273.15;
                let tmax_c = bs.t_max_k - 273.15;
                let verdict = if tmax_c > dryout_c {
                    AuditVerdict::Fail
                } else if tmax_c > dryout_c - 10.0 {
                    AuditVerdict::Marginal
                } else {
                    AuditVerdict::Pass
                };
                checks.push(AuditCheckItem {
                    name_ko: format!("히트파이프/VC 드라이아웃 한계 ({})", bs.name),
                    name_en: format!("Heat Pipe / VC Dryout Limit ({})", bs.name),
                    measured: format!("{tmax_c:.1}°C"),
                    requirement: format!("≤ {dryout_c:.0}°C"),
                    verdict,
                });
            } else if mat.is_phase_change() {
                let f_liq = mat.melt_fraction_at(bs.t_mean_k) * 100.0;
                let verdict = if f_liq > 95.0 {
                    AuditVerdict::Marginal
                } else {
                    AuditVerdict::Pass
                };
                checks.push(AuditCheckItem {
                    name_ko: format!("PCM 잠열 용융률 ({})", bs.name),
                    name_en: format!("PCM Latent Melt Fraction ({})", bs.name),
                    measured: format!("{f_liq:.0}% (T_m={:.0}°C)", mat.melt_temp_k - 273.15),
                    requirement: "< 95% (잠열 여유 확보)".into(),
                    verdict,
                });
            }
        }
    }

    {
        let e_verdict = if energy_err > scene.criteria.max_energy_error {
            AuditVerdict::Fail
        } else if energy_err > scene.criteria.max_energy_error * 0.5 {
            AuditVerdict::Marginal
        } else {
            AuditVerdict::Pass
        };
        checks.push(AuditCheckItem {
            name_ko: "전역 에너지 보존 정밀도".into(),
            name_en: "Global Energy Conservation".into(),
            measured: format!("{:.3}%", energy_err * 100.0),
            requirement: format!("≤ {:.1}%", scene.criteria.max_energy_error * 100.0),
            verdict: e_verdict,
        });
    }
    if !stats.converged {
        checks.push(AuditCheckItem {
            name_ko: "비선형 반복 수렴".into(),
            name_en: "Nonlinear Convergence".into(),
            measured: format!("미수렴 ({}회 / iterations)", stats.nonlinear_iterations),
            requirement: "ΔT < 1e-4 K".into(),
            verdict: AuditVerdict::Marginal,
        });
    }

    let overall = if checks.iter().any(|c| c.verdict == AuditVerdict::Fail) {
        AuditVerdict::Fail
    } else if checks.iter().any(|c| c.verdict == AuditVerdict::Marginal) {
        AuditVerdict::Marginal
    } else {
        AuditVerdict::Pass
    };
    let spec_audit = ThermalSpecAudit {
        overall,
        min_temp_margin_c,
        min_stress_fos: min_stress_fos.min(99.9),
        checks,
    };

    let flux_streamlines = {
        // Trace on the display grid, whose cells are uniform.
        let mut voxel_of_grid = vec![usize::MAX; display.len()];
        let (mut grid_of_voxel, mut flux, mut mag, mut temp) = (vec![], vec![], vec![], vec![]);
        for (g, &a) in display.iter().enumerate() {
            if a != NONE {
                voxel_of_grid[g] = grid_of_voxel.len();
                grid_of_voxel.push(g);
                flux.push(dof_flux_vec[a as usize]);
                mag.push(cell_flux_mag[a as usize]);
                temp.push(t_dof[a as usize]);
            }
        }
        build_heat_flux_streamlines(
            dims,
            b_min,
            cell_size,
            &voxel_of_grid,
            &grid_of_voxel,
            &flux,
            &mag,
            &temp,
        )
    };

    let mut sol = ThermalSolution3D {
        dims,
        grid_min: b_min,
        grid_max: b_max,
        cell_size,
        grid_temps_k,
        combined_mesh,
        vertex_temps_k,
        vertex_flux_w_m2,
        vertex_stress_mpa,
        flux_vectors,
        flux_streamlines,
        t_min_k: t_min,
        t_mean_k: t_mean,
        t_max_k: t_max,
        hotspot_pos,
        total_heat_in_w: q_in_total + rates.fixed_in,
        q_convection_out_w: q_conv_out,
        q_radiation_out_w: q_rad_out,
        q_fixed_out_w: rates.fixed_out,
        energy_balance_rel_err: energy_err,
        r_theta_ja_k_w: r_theta,
        max_thermal_stress_mpa,
        linear_iterations: stats.linear_iterations,
        nonlinear_iterations: stats.nonlinear_iterations,
        final_residual: stats.final_residual,
        residual_history: stats.residual_history,
        body_summaries,
        transient_frames,
        cfd_result,
        probe_readings,
        spec_audit,
        jedec_metrics: None,
        diagnosis_ko,
        diagnosis_en,
        solver_dims: fvm.dims,
        solver_cells: n_dof,
        field: Some(Arc::new(field)),
    };
    sol.jedec_metrics =
        source_paths.and_then(|paths| crate::jedec::compute_jedec_metrics(scene, &sol, &paths));
    on_progress(100, "3D 열해석 완료");
    Ok(sol)
}

/// Traces continuous 3D heat-flux streamlines (`q'' = -k grad T`) via bidirectional RK2 midpoint
/// integration from high-flux / hot regions through the solid assembly toward cooled surfaces.
#[allow(clippy::too_many_arguments)]
fn build_heat_flux_streamlines(
    dims: [usize; 3],
    grid_min: [f32; 3],
    cell_size: [f32; 3],
    grid_to_dof: &[usize],
    dof_to_grid: &[usize],
    dof_flux_vec: &[[f32; 3]],
    cell_flux_mag: &[f32],
    t_dof: &[f64],
) -> Vec<HeatFluxStreamline> {
    let [nx, ny, nz] = dims;
    let [dx, dy, dz] = cell_size;
    let n_dof = dof_to_grid.len();
    if n_dof == 0 {
        return Vec::new();
    }

    let max_q = cell_flux_mag.iter().copied().fold(0.0_f32, f32::max);
    if max_q < 1.0 {
        return Vec::new();
    }

    // 2-pass 3D solid-only Gaussian/Laplacian vector smoothing so streamlines trace smooth,
    // organic conduction curves instead of staircase voxel zigzags (preserving flux magnitude).
    let mut smooth_flux = dof_flux_vec.to_vec();
    let mut scratch_flux = vec![[0.0_f32; 3]; n_dof];
    for _ in 0..2 {
        for dof in 0..n_dof {
            let g = dof_to_grid[dof];
            let ix = g % nx;
            let iy = (g / nx) % ny;
            let iz = g / (nx * ny);
            let c = smooth_flux[dof];
            let mut sum = [0.0_f32; 3];
            let mut cnt = 0.0_f32;
            let nb_coords = [
                (ix > 0).then(|| g - 1),
                (ix + 1 < nx).then(|| g + 1),
                (iy > 0).then(|| g - nx),
                (iy + 1 < ny).then(|| g + nx),
                (iz > 0).then(|| g - nx * ny),
                (iz + 1 < nz).then(|| g + nx * ny),
            ];
            for nb in nb_coords.into_iter().flatten() {
                let nb_dof = grid_to_dof[nb];
                if nb_dof != usize::MAX {
                    let nv = smooth_flux[nb_dof];
                    sum[0] += nv[0];
                    sum[1] += nv[1];
                    sum[2] += nv[2];
                    cnt += 1.0;
                }
            }
            if cnt > 0.0 {
                scratch_flux[dof] = [
                    0.46 * c[0] + 0.54 * (sum[0] / cnt),
                    0.46 * c[1] + 0.54 * (sum[1] / cnt),
                    0.46 * c[2] + 0.54 * (sum[2] / cnt),
                ];
            } else {
                scratch_flux[dof] = c;
            }
        }
        std::mem::swap(&mut smooth_flux, &mut scratch_flux);
    }

    let domain_diag =
        ((nx as f32 * dx).powi(2) + (ny as f32 * dy).powi(2) + (nz as f32 * dz).powi(2))
            .sqrt()
            .max(1e-4);
    let min_cell = dx.min(dy).min(dz).max(1e-5);
    let ds = (min_cell * 0.36).max(domain_diag / 96.0);

    // Trilinear interpolation of (smoothed flux_vec, temp_k) over valid solid cells
    let sample_flux_temp = |p: [f32; 3]| -> Option<([f32; 3], f32)> {
        let fx = (p[0] - grid_min[0]) / dx - 0.5;
        let fy = (p[1] - grid_min[1]) / dy - 0.5;
        let fz = (p[2] - grid_min[2]) / dz - 0.5;
        if fx < -0.5
            || fy < -0.5
            || fz < -0.5
            || fx > nx as f32 - 0.5
            || fy > ny as f32 - 0.5
            || fz > nz as f32 - 0.5
        {
            return None;
        }
        let cx = fx.clamp(0.0, (nx.saturating_sub(1)) as f32);
        let cy = fy.clamp(0.0, (ny.saturating_sub(1)) as f32);
        let cz = fz.clamp(0.0, (nz.saturating_sub(1)) as f32);
        let x0 = cx.floor() as usize;
        let y0 = cy.floor() as usize;
        let z0 = cz.floor() as usize;
        let x1 = (x0 + 1).min(nx - 1);
        let y1 = (y0 + 1).min(ny - 1);
        let z1 = (z0 + 1).min(nz - 1);
        let tx = cx - x0 as f32;
        let ty = cy - y0 as f32;
        let tz = cz - z0 as f32;

        let mut q_acc = [0.0_f32; 3];
        let mut t_acc = 0.0_f32;
        let mut w_sum = 0.0_f32;
        for (xi, wx) in [(x0, 1.0 - tx), (x1, tx)] {
            for (yi, wy) in [(y0, 1.0 - ty), (y1, ty)] {
                for (zi, wz) in [(z0, 1.0 - tz), (z1, tz)] {
                    let g = xi + yi * nx + zi * nx * ny;
                    let dof = grid_to_dof[g];
                    if dof != usize::MAX {
                        let w = wx * wy * wz;
                        let q = smooth_flux[dof];
                        q_acc[0] += q[0] * w;
                        q_acc[1] += q[1] * w;
                        q_acc[2] += q[2] * w;
                        t_acc += t_dof[dof] as f32 * w;
                        w_sum += w;
                    }
                }
            }
        }
        if w_sum < 0.22 {
            return None;
        }
        Some((
            [q_acc[0] / w_sum, q_acc[1] / w_sum, q_acc[2] / w_sum],
            t_acc / w_sum,
        ))
    };

    // Rank solid cells by flux magnitude (prioritizing strong thermal transport corridors)
    let mut candidates: Vec<(usize, f32)> = (0..n_dof)
        .filter_map(|dof| {
            let qm = cell_flux_mag[dof];
            if qm >= max_q * 0.07 {
                Some((dof, qm))
            } else {
                None
            }
        })
        .collect();
    candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    // Spatially Poisson-like thin seeds (rich 48-line pool for live 35%..150% UI density scaling)
    let min_sep = domain_diag * 0.070;
    let min_sep2 = min_sep * min_sep;
    let max_seeds = 48usize;
    let mut seeds: Vec<[f32; 3]> = Vec::with_capacity(max_seeds);
    for (dof, _) in candidates {
        if seeds.len() >= max_seeds {
            break;
        }
        let g = dof_to_grid[dof];
        let ix = g % nx;
        let iy = (g / nx) % ny;
        let iz = g / (nx * ny);
        let p = [
            grid_min[0] + (ix as f32 + 0.5) * dx,
            grid_min[1] + (iy as f32 + 0.5) * dy,
            grid_min[2] + (iz as f32 + 0.5) * dz,
        ];
        if seeds.iter().all(|s| {
            let ddx = p[0] - s[0];
            let ddy = p[1] - s[1];
            let ddz = p[2] - s[2];
            ddx * ddx + ddy * ddy + ddz * ddz >= min_sep2
        }) {
            seeds.push(p);
        }
    }

    let q_stop = max_q * 0.014;
    let max_half_steps = 68usize;

    let trace_dir = |start: [f32; 3], sign: f32| -> Vec<FluxStreamPoint> {
        let mut out = Vec::with_capacity(max_half_steps);
        let mut p = start;
        for _ in 0..max_half_steps {
            let Some((q1, t1)) = sample_flux_temp(p) else {
                break;
            };
            let m1 = (q1[0] * q1[0] + q1[1] * q1[1] + q1[2] * q1[2]).sqrt();
            if m1 < q_stop {
                break;
            }
            out.push(FluxStreamPoint {
                pos: p,
                flux_w_m2: m1,
                temp_k: t1,
                arc_norm: 0.0,
            });
            let mid = [
                p[0] + sign * (q1[0] / m1) * (0.5 * ds),
                p[1] + sign * (q1[1] / m1) * (0.5 * ds),
                p[2] + sign * (q1[2] / m1) * (0.5 * ds),
            ];
            let Some((q2, _)) = sample_flux_temp(mid) else {
                break;
            };
            let m2 = (q2[0] * q2[0] + q2[1] * q2[1] + q2[2] * q2[2]).sqrt();
            if m2 < q_stop {
                break;
            }
            p = [
                p[0] + sign * (q2[0] / m2) * ds,
                p[1] + sign * (q2[1] / m2) * ds,
                p[2] + sign * (q2[2] / m2) * ds,
            ];
        }
        out
    };

    let mut streamlines = Vec::with_capacity(seeds.len());
    for seed in seeds {
        let mut back = trace_dir(seed, -1.0);
        let fwd = trace_dir(seed, 1.0);
        back.reverse();
        let mut pts = back;
        if !pts.is_empty() && !fwd.is_empty() {
            pts.extend_from_slice(&fwd[1..]);
        } else {
            pts.extend(fwd);
        }
        if pts.len() >= 6 {
            let n = pts.len();
            let mut acc = 0.0_f32;
            let mut lens = vec![0.0_f32; n];
            for i in 1..n {
                let ddx = pts[i].pos[0] - pts[i - 1].pos[0];
                let ddy = pts[i].pos[1] - pts[i - 1].pos[1];
                let ddz = pts[i].pos[2] - pts[i - 1].pos[2];
                acc += (ddx * ddx + ddy * ddy + ddz * ddz).sqrt();
                lens[i] = acc;
            }
            if acc >= domain_diag * 0.065 {
                for i in 0..n {
                    pts[i].arc_norm = lens[i] / acc;
                }
                streamlines.push(HeatFluxStreamline { points: pts });
            }
        }
    }

    streamlines
}

/// Solved surface temperature [K] of `body` at a point of its surface mesh; `None` for solutions
/// without the solver field.
pub(crate) fn body_surface_temperature(
    sol: &ThermalSolution3D,
    body: usize,
    p: DVec3,
) -> Option<f64> {
    let field = sol.field.as_ref()?;
    let reach = 2.0 * sol.cell_size.iter().copied().fold(0.0_f32, f32::max) as f64;
    Some(field.eval(&field.stencil(p, body as u32, reach)?))
}

/// Samples the solved 3D temperature field `[K]` at any arbitrary world coordinate `pos_m` [m]
/// using trilinear interpolation over valid solid cells (`None` if point is in air/outside domain).
pub fn sample_solution_at_point(sol: &ThermalSolution3D, pos_m: [f32; 3]) -> Option<f64> {
    if let Some(field) = &sol.field {
        // Same tolerance as the display grid below: up to 0.6 cells outside the solid.
        let reach = 0.6 * sol.cell_size.iter().copied().fold(0.0_f32, f32::max) as f64;
        return field.sample(to_dvec3(pos_m), reach);
    }
    let [nx, ny, nz] = sol.dims;
    let [dx, dy, dz] = sol.cell_size;
    let fx = (pos_m[0] - sol.grid_min[0]) / dx - 0.5;
    let fy = (pos_m[1] - sol.grid_min[1]) / dy - 0.5;
    let fz = (pos_m[2] - sol.grid_min[2]) / dz - 0.5;
    if fx < -0.6
        || fx > (nx as f32 - 0.4)
        || fy < -0.6
        || fy > (ny as f32 - 0.4)
        || fz < -0.6
        || fz > (nz as f32 - 0.4)
    {
        return None;
    }
    let i0 = (fx.floor().max(0.0) as usize).min(nx - 1);
    let j0 = (fy.floor().max(0.0) as usize).min(ny - 1);
    let k0 = (fz.floor().max(0.0) as usize).min(nz - 1);
    let i1 = (i0 + 1).min(nx - 1);
    let j1 = (j0 + 1).min(ny - 1);
    let k1 = (k0 + 1).min(nz - 1);
    let wx = (fx - i0 as f32).clamp(0.0, 1.0) as f64;
    let wy = (fy - j0 as f32).clamp(0.0, 1.0) as f64;
    let wz = (fz - k0 as f32).clamp(0.0, 1.0) as f64;

    let mut w_sum = 0.0;
    let mut t_sum = 0.0;
    for (ii, w_x) in [(i0, 1.0 - wx), (i1, wx)] {
        for (jj, w_y) in [(j0, 1.0 - wy), (j1, wy)] {
            for (kk, w_z) in [(k0, 1.0 - wz), (k1, wz)] {
                let g = ii + jj * nx + kk * nx * ny;
                let tk = sol.grid_temps_k[g];
                if tk.is_finite() {
                    let w = (w_x * w_y * w_z).max(1e-4);
                    w_sum += w;
                    t_sum += w * tk as f64;
                }
            }
        }
    }
    if w_sum > 0.0 {
        Some(t_sum / w_sum)
    } else {
        None
    }
}

/// Samples a 1D spatial temperature profile `T(coord)` along axis `0=X, 1=Y, 2=Z` passing through
/// normalized transverse coordinates `(frac_u, frac_v)` in `0.0..=1.0` (e.g. `(0.5, 0.5)` = centerline).
pub fn sample_line_profile(
    sol: &ThermalSolution3D,
    axis: usize,
    frac_u: f32,
    frac_v: f32,
    n_samples: usize,
) -> Vec<LineProfilePoint> {
    let n = n_samples.clamp(8, 120);
    let ax = axis.min(2);
    let fu = frac_u.clamp(0.0, 1.0);
    let fv = frac_v.clamp(0.0, 1.0);
    let mut pts = Vec::with_capacity(n);

    for k in 0..n {
        let f = k as f32 / (n - 1) as f32;
        let pos = match ax {
            0 => [
                sol.grid_min[0] + f * (sol.grid_max[0] - sol.grid_min[0]),
                sol.grid_min[1] + fu * (sol.grid_max[1] - sol.grid_min[1]),
                sol.grid_min[2] + fv * (sol.grid_max[2] - sol.grid_min[2]),
            ],
            1 => [
                sol.grid_min[0] + fu * (sol.grid_max[0] - sol.grid_min[0]),
                sol.grid_min[1] + f * (sol.grid_max[1] - sol.grid_min[1]),
                sol.grid_min[2] + fv * (sol.grid_max[2] - sol.grid_min[2]),
            ],
            _ => [
                sol.grid_min[0] + fu * (sol.grid_max[0] - sol.grid_min[0]),
                sol.grid_min[1] + fv * (sol.grid_max[1] - sol.grid_min[1]),
                sol.grid_min[2] + f * (sol.grid_max[2] - sol.grid_min[2]),
            ],
        };
        if let Some(tk) = sample_solution_at_point(sol, pos) {
            pts.push(LineProfilePoint {
                coord_mm: pos[ax] as f64 * 1e3,
                t_c: tk - 273.15,
            });
        }
    }
    pts
}

/// Richardson extrapolation and grid convergence index of a grid study.
struct GridConvergence {
    extrapolated: f64,
    gci_fine_pct: f64,
}

/// ASME V&V 20 / Celik et al., *J. Fluids Eng.* 130 (2008): `samples` are `(cell size, value)` from
/// coarse to fine and `reference` is the magnitude that errors are related to.
fn grid_convergence(samples: &[(f64, f64)], reference: f64) -> GridConvergence {
    let n = samples.len();
    let (h1, f1) = samples[n - 1];
    let (h2, f2) = samples[n - 2];
    let e21 = f2 - f1;
    let r21 = h2 / h1;
    // Observed order from the three finest grids. The solver is second-order, so anything above
    // 2 is coincidental cancellation; below 0.5 or oscillating means "not in the asymptotic range",
    // where the lower limit gives the conservative (largest) estimate.
    let observed = (n >= 3).then(|| {
        let (h3, f3) = samples[n - 3];
        let (e32, r32) = (f3 - f2, h3 / h2);
        if e21 * e32 <= 0.0 {
            return if e21 == 0.0 { 2.0 } else { 0.5 };
        }
        let mut p = 2.0_f64;
        for _ in 0..100 {
            let q = ((r21.powf(p) - 1.0) / (r32.powf(p) - 1.0)).ln();
            p = (((e32 / e21).ln() + q).abs() / r21.ln()).clamp(0.5, 2.0);
        }
        p
    });
    // Safety factor 1.25 with a measured order, 3.0 when the order had to be assumed.
    let (p, safety) = observed.map_or((1.0, 3.0), |p| (p, 1.25));
    let denom = r21.powf(p) - 1.0;
    GridConvergence {
        extrapolated: f1 - e21 / denom,
        gci_fine_pct: (safety * e21.abs() / reference.max(1e-3) / denom * 100.0).min(999.0),
    }
}

/// Runs an ASME V&V 20 Multi-Grid Mesh Convergence Study (Coarse -> Medium -> Fine) and computes
/// Richardson-extrapolated asymptotic `T_max` and Fine-Grid Convergence Index (`GCI_fine %`).
pub fn run_mesh_convergence_study(
    base_scene: &ThermalScene3D,
    resolutions: &[usize],
) -> anyhow::Result<MeshConvergenceStudy> {
    let mut res_list: Vec<usize> = if resolutions.is_empty() {
        vec![20, 30, 42]
    } else {
        resolutions.to_vec()
    };
    // Clamp before removing duplicates: two requests beyond the limit are the same grid.
    for r in &mut res_list {
        *r = (*r).clamp(14, 104);
    }
    res_list.sort_unstable();
    res_list.dedup();
    if res_list.len() < 2 {
        res_list = vec![20, 30, 42];
    }

    let mut points = Vec::with_capacity(res_list.len());
    for &res in &res_list {
        let mut sc = base_scene.clone();
        sc.grid_resolution = res;
        sc.transient_duration_s = 0.0; // steady-state GCI audit
        let t0 = std::time::Instant::now();
        let sol = solve_thermal_3d(&sc)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        let active_dofs = sol.solver_cells;
        points.push(MeshConvergencePoint {
            grid_resolution: sc.grid_resolution,
            active_dofs,
            t_max_c: sol.t_max_k - 273.15,
            t_min_c: sol.t_min_k - 273.15,
            r_theta_ja_k_w: sol.r_theta_ja_k_w,
            energy_balance_err_pct: sol.energy_balance_rel_err * 100.0,
            solve_time_ms: elapsed_ms,
        });
    }

    let fine = points.last().unwrap();
    let t_ref_c = base_scene.t_ambient_k - 273.15;
    let gci = grid_convergence(
        &points
            .iter()
            .map(|p| (1.0 / p.grid_resolution as f64, p.t_max_c))
            .collect::<Vec<_>>(),
        (fine.t_max_c - t_ref_c).abs(),
    );
    let richardson_t_max_c = gci.extrapolated;
    let gci_fine_pct = gci.gci_fine_pct;
    let converged = gci_fine_pct <= 3.0;

    let summary_ko = format!(
        "격자 수렴성 검증 ({}→{}): GCI={:.2}% | 리처드슨 외삽 T_max,∞={:.2}°C ({})",
        points.first().unwrap().grid_resolution,
        fine.grid_resolution,
        gci_fine_pct,
        richardson_t_max_c,
        if converged {
            "격자 독립성 확보 ✓"
        } else {
            "해상도 추가 상향 권장"
        }
    );
    let summary_en = format!(
        "Mesh Convergence ({}->{}) | GCI_fine={:.2}% | Richardson T_max={:.2}°C ({})",
        points.first().unwrap().grid_resolution,
        fine.grid_resolution,
        gci_fine_pct,
        richardson_t_max_c,
        if converged {
            "Converged"
        } else {
            "Refine further"
        }
    );

    Ok(MeshConvergenceStudy {
        points,
        richardson_t_max_c,
        gci_fine_pct,
        converged,
        summary_ko,
        summary_en,
    })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OptimizationIteration {
    pub iter: usize,
    pub fin_count: usize,
    pub fin_height_mm: f64,
    pub t_max_c: f64,
    pub r_theta_ja_k_w: f64,
    pub pressure_drop_pa: Option<f64>,
    pub mass_g: f64,
    pub feasible: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClosedLoopOptResult {
    pub best_params: crate::hx::HeatsinkParams,
    pub best_scene: ThermalScene3D,
    pub best_solution: ThermalSolution3D,
    pub iterations: Vec<OptimizationIteration>,
    pub target_met: bool,
}

/// Closed-loop 3D FVM + optional CFD heatsink geometry optimizer targeting `t_target_max_k` and optional `max_dp_pa`.
pub fn closed_loop_heatsink_optimize(
    base_params: &crate::hx::HeatsinkParams,
    t_target_max_k: f64,
    max_dp_pa: Option<f64>,
    enable_cfd: bool,
) -> anyhow::Result<ClosedLoopOptResult> {
    let mat = SolidMaterial::preset(base_params.material);
    let fin_candidates = [7usize, 10, 13, 16];
    let height_candidates = [0.024_f64, 0.032, 0.044];

    let mut iterations = Vec::new();
    let mut best_params = base_params.clone();
    let mut best_score = f64::INFINITY;
    let mut any_feasible = false;

    for &nf in &fin_candidates {
        for &fh in &height_candidates {
            let mut hp = base_params.clone();
            hp.fin_count = nf;
            hp.fin_height_m = fh;
            // Ensure minimum fin gap >= 1.5 mm
            let gap = (hp.base_width_m - nf as f64 * hp.fin_thickness_m)
                / (nf.saturating_sub(1).max(1) as f64);
            if gap < 0.0015 {
                continue;
            }
            let mut sc = ThermalScene3D::from_heatsink(&hp);
            sc.grid_resolution = 24;
            sc.cfd.enabled = enable_cfd;
            sc.cfd.t_inlet_k = sc.t_ambient_k;
            sc.cfd.inlet_velocity_m_s = hp.air_velocity_m_s.max(0.5);
            let Ok(sol) = solve_thermal_3d(&sc) else {
                continue;
            };
            let dp = sol.cfd_result.as_ref().map(|c| c.pressure_drop_pa);
            let vol_m3 = hp.base_width_m * hp.base_length_m * hp.base_thickness_m
                + nf as f64 * hp.fin_thickness_m * hp.base_length_m * fh;
            let mass_g = vol_m3 * mat.rho_kg_m3 * 1e3;
            let dp_ok = match (dp, max_dp_pa) {
                (Some(d), Some(lim)) => d <= lim,
                _ => true,
            };
            let feasible = sol.t_max_k <= t_target_max_k && dp_ok;
            // Prefer feasible designs with lowest mass, else lowest junction temperature
            let score = if feasible {
                mass_g
            } else {
                100_000.0 + (sol.t_max_k - t_target_max_k).max(0.0) * 100.0 + mass_g * 0.1
            };
            if feasible {
                any_feasible = true;
            }
            if score < best_score {
                best_score = score;
                best_params = hp;
            }
            iterations.push(OptimizationIteration {
                iter: iterations.len() + 1,
                fin_count: nf,
                fin_height_mm: fh * 1e3,
                t_max_c: sol.t_max_k - 273.15,
                r_theta_ja_k_w: sol.r_theta_ja_k_w.unwrap_or(0.0),
                pressure_drop_pa: dp,
                mass_g,
                feasible,
            });
        }
    }

    // Final high-resolution verification solve on winning geometry
    let mut best_scene = ThermalScene3D::from_heatsink(&best_params);
    best_scene.grid_resolution = 34;
    best_scene.cfd.enabled = enable_cfd;
    best_scene.cfd.t_inlet_k = best_scene.t_ambient_k;
    best_scene.cfd.inlet_velocity_m_s = best_params.air_velocity_m_s.max(0.5);
    let best_solution = solve_thermal_3d(&best_scene)?;

    Ok(ClosedLoopOptResult {
        best_params,
        best_scene,
        best_solution,
        iterations,
        target_met: any_feasible,
    })
}

/// Computes an exaggerated thermo-elastic thermal warpage/expansion mesh `(warped_mesh, max_disp_um)`
/// using each body's CTE `alpha` and temperature rise `(T - T_ref)` anchored at base `z = grid_min[2]`.
pub fn build_warped_mesh(
    scene: &ThermalScene3D,
    sol: &ThermalSolution3D,
    exaggeration_scale: f32,
) -> (TriMesh, f64) {
    let mut warped = sol.combined_mesh.clone();
    let t_ref = scene.t_ambient_k as f32;
    let cx = 0.5 * (sol.grid_min[0] + sol.grid_max[0]);
    let cy = 0.5 * (sol.grid_min[1] + sol.grid_max[1]);
    let z_base = sol.grid_min[2];
    let z_span = (sol.grid_max[2] - sol.grid_min[2]).max(1e-4);

    // Map vertex offset ranges to each body's CTE
    let mut vert_cte = vec![20.0e-6_f32; warped.positions.len()];
    let mut off = 0usize;
    for b in &scene.bodies {
        let cte = b.effective_material().cte_1_k as f32;
        let cnt = b.mesh.positions.len();
        let end = (off + cnt).min(vert_cte.len());
        for c in &mut vert_cte[off..end] {
            *c = cte;
        }
        off = end;
    }

    let mut max_disp_m = 0.0_f64;
    for (vi, p) in warped.positions.iter_mut().enumerate() {
        let tk = sol.vertex_temps_k.get(vi).copied().unwrap_or(t_ref);
        let dt = (tk - t_ref).clamp(-200.0, 1200.0);
        let cte = vert_cte[vi];
        let rx = p[0] - cx;
        let ry = p[1] - cy;
        let rz = p[2] - z_base;
        // Free thermal expansion + bimetallic upward bow curvature proportional to radial distance^2
        let eps = cte * dt;
        let ux = eps * rx;
        let uy = eps * ry;
        let bow_z = 0.35 * eps * ((rx * rx + ry * ry) / z_span);
        let uz = eps * rz + bow_z;
        let mag = ((ux * ux + uy * uy + uz * uz) as f64).sqrt();
        if mag > max_disp_m {
            max_disp_m = mag;
        }
        if exaggeration_scale > 1e-4 {
            p[0] += ux * exaggeration_scale;
            p[1] += uy * exaggeration_scale;
            p[2] += uz * exaggeration_scale;
        }
    }
    if exaggeration_scale > 1e-4 {
        warped.recompute_normals();
    }
    (warped, max_disp_m * 1e6)
}

/// Builds a viewport-ready display mesh composing thermal warpage (`warpage_scale`),
/// radial/Z exploded assembly separation (`explode_factor` in `0.0..=1.0`),
/// and per-body visibility filtering (`hidden_bodies`), while keeping vertex indices aligned
/// with `sol.vertex_temps_k` / `vertex_flux_w_m2` / `vertex_stress_mpa`.
pub fn build_display_mesh(
    scene: &ThermalScene3D,
    sol: &ThermalSolution3D,
    warpage_scale: f32,
    explode_factor: f32,
    hidden_bodies: &[bool],
) -> (TriMesh, f64) {
    let (mut mesh, max_um) = if warpage_scale > 0.5 {
        build_warped_mesh(scene, sol, warpage_scale)
    } else {
        (sol.combined_mesh.clone(), 0.0)
    };

    let any_hidden = hidden_bodies.iter().any(|&h| h);
    let do_explode = explode_factor > 1e-3 && scene.bodies.len() > 1;
    if !any_hidden && !do_explode {
        return (mesh, max_um);
    }

    let mn = Vec3::from_array(sol.grid_min);
    let mx = Vec3::from_array(sol.grid_max);
    let assembly_center = 0.5 * (mn + mx);
    let diag = (mx - mn).length().max(0.02);

    // Precompute per-body vertex ranges and index ranges
    let mut vert_ranges = Vec::with_capacity(scene.bodies.len());
    let mut tri_ranges = Vec::with_capacity(scene.bodies.len());
    let mut v_off = 0usize;
    let mut t_off = 0usize;
    for b in &scene.bodies {
        let vc = b.mesh.positions.len();
        let tc = b.mesh.indices.len();
        let v_end = (v_off + vc).min(mesh.positions.len());
        let t_end = (t_off + tc).min(mesh.indices.len());
        vert_ranges.push((v_off, v_end));
        tri_ranges.push((t_off, t_end));
        v_off = v_end;
        t_off = t_end;
    }

    if do_explode {
        for (bi, b) in scene.bodies.iter().enumerate() {
            let (vs, ve) = vert_ranges[bi];
            if vs >= ve {
                continue;
            }
            let (bmn, bmx) = b.mesh.bounds();
            let b_center = 0.5 * (Vec3::from_array(bmn) + Vec3::from_array(bmx));
            let mut dir = b_center - assembly_center;
            if dir.length_squared() < 1e-8 {
                // Separate co-centered stacked layers gently along +Z by body index
                dir = Vec3::new(
                    0.0,
                    0.0,
                    (bi as f32 - 0.5 * (scene.bodies.len() as f32 - 1.0)) * diag * 0.25,
                );
            }
            // Emphasize Z separation slightly for PCB/TIM/Heatsink stacks
            let offset =
                Vec3::new(dir.x * 1.1, dir.y * 1.1, dir.z * 1.65) * (explode_factor * 1.35);
            for p in &mut mesh.positions[vs..ve] {
                p[0] += offset.x;
                p[1] += offset.y;
                p[2] += offset.z;
            }
        }
    }

    if any_hidden {
        let mut filtered_indices = Vec::with_capacity(mesh.indices.len());
        for (bi, &(ts, te)) in tri_ranges.iter().enumerate() {
            if hidden_bodies.get(bi).copied().unwrap_or(false) {
                continue;
            }
            filtered_indices.extend_from_slice(&mesh.indices[ts..te]);
        }
        mesh.indices = filtered_indices;
    }

    (mesh, max_um)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh3d::{
        BodyPart, ContactInterface, FaceBoundaryKind, FaceBoundaryPatch, FaceSide, ThermalPreset3D,
    };

    #[test]
    fn steady_cpu_heatsink_conserves_energy_and_converges() {
        let scene = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        let sol = solve_thermal_3d(&scene).expect("3D solver succeeds");
        assert!(sol.final_residual < 1e-6, "residual={}", sol.final_residual);
        assert!(sol.t_max_k > scene.t_ambient_k + 5.0);
        assert!(sol.t_max_k < 420.0, "realistic CPU temp: {} K", sol.t_max_k);
        assert!(
            sol.energy_balance_rel_err < 0.03,
            "energy balance err={}",
            sol.energy_balance_rel_err
        );
    }

    #[test]
    fn transient_simulation_heats_monotonically_toward_steady_state() {
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::MultiChipPcb);
        scene.grid_resolution = 22;
        scene.transient_duration_s = 30.0;
        scene.transient_dt_s = 5.0;
        let sol = solve_thermal_3d(&scene).expect("transient solver succeeds");
        assert!(sol.transient_frames.len() >= 4);
        let first = sol.transient_frames.first().unwrap().t_max_k;
        let last = sol.transient_frames.last().unwrap().t_max_k;
        assert!(last > first + 2.0, "heated from {first} to {last}");
    }

    #[test]
    fn contact_resistance_raises_junction_temperature_and_conserves_energy() {
        let mut s_ideal = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        s_ideal.grid_resolution = 34;
        let sol_ideal = solve_thermal_3d(&s_ideal).expect("ideal contact solve");

        let mut s_poor = s_ideal.clone();
        s_poor.default_contact_resistance_m2_k_w = 3.5e-4; // High dry-contact resistance
        let sol_poor = solve_thermal_3d(&s_poor).expect("high contact R solve");

        assert!(
            sol_poor.t_max_k > sol_ideal.t_max_k + 8.0,
            "poor contact {} K should exceed ideal {} K by >8K",
            sol_poor.t_max_k,
            sol_ideal.t_max_k
        );
        assert!(
            sol_poor.energy_balance_rel_err < 0.02,
            "energy err={}",
            sol_poor.energy_balance_rel_err
        );

        // Also test explicit body-pair ContactInterface on MultiChipPcb
        let mut pcb_ideal = ThermalScene3D::from_preset(ThermalPreset3D::MultiChipPcb);
        pcb_ideal.grid_resolution = 30;
        let p0 = solve_thermal_3d(&pcb_ideal).expect("pcb ideal");
        let mut pcb_ci = pcb_ideal.clone();
        pcb_ci.contact_interfaces.push(ContactInterface {
            body_a: "Main_SoC_Die".into(),
            body_b: "Copper_Heat_Spreader".into(),
            resistance_m2_k_w: 8.0e-4,
        });
        let p1 = solve_thermal_3d(&pcb_ci).expect("pcb contact interface");
        assert!(
            p1.t_max_k > p0.t_max_k + 4.0,
            "SoC contact interface {} K should exceed ideal {} K",
            p1.t_max_k,
            p0.t_max_k
        );
    }

    #[test]
    fn per_face_heat_flux_and_fixed_temp_bcs_work_and_conserve_energy() {
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::MultiChipPcb);
        scene.grid_resolution = 22;
        scene.face_bcs.push(FaceBoundaryPatch {
            body_name: Some("Copper_Heat_Spreader".into()),
            side: FaceSide::PosZ,
            kind: FaceBoundaryKind::HeatFlux { q_w_m2: 8_000.0 },
        });
        scene.face_bcs.push(FaceBoundaryPatch {
            body_name: Some("MultiLayer_Cu_PCB".into()),
            side: FaceSide::NegZ,
            kind: FaceBoundaryKind::FixedTemp { t_k: 295.15 },
        });
        let sol = solve_thermal_3d(&scene).expect("face BC solve");
        assert!(sol.final_residual < 1e-6);
        assert!(
            sol.energy_balance_rel_err < 0.03,
            "face BC energy err={}",
            sol.energy_balance_rel_err
        );
    }

    #[test]
    fn conjugate_cfd_coupling_computes_pressure_drop_and_reports() {
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        scene.grid_resolution = 26;
        scene.cfd.enabled = true;
        scene.cfd.inlet_velocity_m_s = 3.2;
        let sol = solve_thermal_3d(&scene).expect("CFD coupled solve");
        let cfd = sol.cfd_result.as_ref().expect("cfd_result present");
        assert!(cfd.pressure_drop_pa > 0.1, "dP={}", cfd.pressure_drop_pa);
        assert!(cfd.delta_t_fluid_k > 0.2, "dT={}", cfd.delta_t_fluid_k);
        assert!(cfd.mean_h_w_m2_k > 5.0);
        assert!(!cfd.flow_arrows.is_empty());
        assert!(!cfd.streamlines.is_empty());
        assert!(
            !sol.flux_streamlines.is_empty(),
            "3D heat-flux streamlines should trace paths from hot die to heatsink fins"
        );

        let csv = crate::report::generate_thermal_csv(&scene, &sol);
        assert!(csv.contains("CFD,PressureDrop"));
        let html = crate::report::generate_thermal_html(&scene, &sol, None);
        assert!(html.contains("KThermo 3D 열전달·유동 엔지니어링 보고서"));
        assert!(html.contains("<svg"));
    }

    #[test]
    fn pulsed_transient_heats_then_cools_after_cutoff() {
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        scene.grid_resolution = 20;
        scene.transient_duration_s = 40.0;
        scene.transient_dt_s = 2.0;
        scene.bodies[0].load_profile = crate::mesh3d::HeatLoadProfile::StepPulse {
            t_on_s: 0.0,
            t_off_s: 14.0,
            off_fraction: 0.0,
        };
        let sol = solve_thermal_3d(&scene).expect("pulsed transient solve");
        let peak_mid = sol
            .transient_frames
            .iter()
            .filter(|f| f.time_s >= 10.0 && f.time_s <= 18.0)
            .map(|f| f.t_max_k)
            .fold(f64::NEG_INFINITY, f64::max);
        let t_end = sol.transient_frames.last().unwrap().t_max_k;
        assert!(
            peak_mid > t_end + 1.0,
            "expected cooldown after pulse cutoff: peak_mid={peak_mid:.2}, t_end={t_end:.2}"
        );
    }

    #[test]
    fn probes_line_profile_audit_and_gci_convergence_work() {
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        scene.grid_resolution = 24;
        scene.criteria.target_max_temp_c = Some(105.0);
        let sol = solve_thermal_3d(&scene).expect("solve with probes");
        assert_eq!(sol.probe_readings.len(), 3);
        // Die center probe must be hotter than fin tip probe
        assert!(
            sol.probe_readings[0].t_c > sol.probe_readings[2].t_c + 2.0,
            "die={}C fin_tip={}C",
            sol.probe_readings[0].t_c,
            sol.probe_readings[2].t_c
        );
        let line_z = sample_line_profile(&sol, 2, 0.5, 0.5, 24);
        assert!(line_z.len() >= 8);
        assert_eq!(sol.spec_audit.overall, AuditVerdict::Pass);

        let gci = run_mesh_convergence_study(&scene, &[18, 26]).expect("GCI study");
        assert_eq!(gci.points.len(), 2);
        assert!(gci.richardson_t_max_c.is_finite());
        assert!(gci.gci_fine_pct >= 0.0);
    }

    #[test]
    fn pcm_latent_heat_arrests_temperature_and_warpage_mesh_displaces() {
        use crate::materials::SolidMaterialId;
        use crate::mesh3d::{HeatLoadProfile, VolumeShape};
        let mesh = TriMesh::box_solid([0.0, 0.0, 0.0], [0.04, 0.04, 0.02]);
        let shape = VolumeShape::Box {
            min: [0.0, 0.0, 0.0],
            max: [0.04, 0.04, 0.02],
        };
        let mut mat_sensible = SolidMaterial::preset(SolidMaterialId::ParaffinPcm55);
        mat_sensible.latent_heat_j_kg = 0.0;

        let sc_pcm = ThermalScene3D {
            title: "PCM_Block".into(),
            bodies: vec![BodyPart {
                name: "PCM_Storage".into(),
                material: SolidMaterialId::ParaffinPcm55,
                mesh: mesh.clone(),
                shape: shape.clone(),
                heat_power_w: 60.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            }],
            t_ambient_k: 323.15,
            initial_temperature_k: 323.15,
            h_conv_w_m2_k: 10.0,
            grid_resolution: 16,
            transient_duration_s: 30.0,
            transient_dt_s: 3.0,
            ..ThermalScene3D::default()
        };
        let mut sc_no_pcm = sc_pcm.clone();
        sc_no_pcm.bodies[0].material = SolidMaterialId::Custom;
        sc_no_pcm.bodies[0].custom_material = Some(mat_sensible);

        let sol_no_pcm = solve_thermal_3d(&sc_no_pcm).expect("sensible solve");
        let sol_pcm = solve_thermal_3d(&sc_pcm).expect("PCM solve");
        assert!(
            sol_pcm.t_max_k < sol_no_pcm.t_max_k - 2.0,
            "PCM latent heat should arrest temperature rise: pcm={:.2}K vs no_pcm={:.2}K",
            sol_pcm.t_max_k,
            sol_no_pcm.t_max_k
        );

        let (warped, max_um) = build_warped_mesh(&sc_pcm, &sol_pcm, 100.0);
        assert_eq!(
            warped.positions.len(),
            sol_pcm.combined_mesh.positions.len()
        );
        assert!(
            max_um > 1.0,
            "Expected nonzero thermal expansion: {max_um} um"
        );
    }

    #[test]
    fn scanline_custom_mesh_voxelizer_and_cancellable_progress_solver_work() {
        use crate::materials::SolidMaterialId;
        use crate::mesh3d::{HeatLoadProfile, TriMesh, VolumeShape};
        use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

        let box_mesh = TriMesh::box_solid([-0.02, -0.02, 0.0], [0.02, 0.02, 0.02]);
        let sc_analytic = ThermalScene3D {
            title: "AnalyticBox".into(),
            bodies: vec![BodyPart {
                name: "Block".into(),
                material: SolidMaterialId::Aluminum6061,
                custom_material: None,
                heat_power_w: 12.0,
                fixed_temperature_k: None,
                mesh: box_mesh.clone(),
                shape: VolumeShape::Box {
                    min: [-0.02, -0.02, 0.0],
                    max: [0.02, 0.02, 0.02],
                },
                load_profile: HeatLoadProfile::Constant,
            }],
            grid_resolution: 22,
            ..ThermalScene3D::default()
        };
        let mut sc_custom = sc_analytic.clone();
        sc_custom.bodies[0].shape = VolumeShape::CustomMesh;

        let sol_box = solve_thermal_3d(&sc_analytic).expect("analytic solve");
        let last_pct = AtomicU8::new(0);
        let cancel_false = AtomicBool::new(false);
        let sol_mesh = solve_thermal_3d_with_progress(&sc_custom, Some(&cancel_false), &|p, _| {
            last_pct.store(p, Ordering::Relaxed);
        })
        .expect("custom scanline solve");

        assert_eq!(last_pct.load(Ordering::Relaxed), 100);
        assert!(
            (sol_mesh.t_max_k - sol_box.t_max_k).abs() < 0.5,
            "Scanline CustomMesh Tmax ({:.2}K) should match Box Tmax ({:.2}K)",
            sol_mesh.t_max_k,
            sol_box.t_max_k
        );

        // Verify cooperative cancellation
        let cancel_true = AtomicBool::new(true);
        let cancelled = solve_thermal_3d_with_progress(&sc_custom, Some(&cancel_true), &|_, _| {});
        assert!(cancelled.is_err(), "Expected cancelled solve to return Err");

        // Verify build_display_mesh visibility filtering & explode
        let sc_cpu = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        let sol_cpu = solve_thermal_3d(&sc_cpu).expect("cpu solve");
        let mut hidden = vec![false; sc_cpu.bodies.len()];
        hidden[0] = true;
        let (disp_hidden, _) = build_display_mesh(&sc_cpu, &sol_cpu, 0.0, 0.4, &hidden);
        assert!(
            disp_hidden.indices.len() < sol_cpu.combined_mesh.indices.len(),
            "Hiding body 0 must reduce rendered triangle count"
        );
    }

    #[test]
    fn jet_engine_hpt_blade_tbc_protects_inconel_core() {
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::JetEngineTurbineBlade);
        scene.grid_resolution = 26;
        let sol = solve_thermal_3d(&scene).expect("jet turbine blade solves");
        assert!(sol.final_residual < 1e-6, "residual={}", sol.final_residual);
        let tbc = sol
            .body_summaries
            .iter()
            .find(|b| b.name == "TBC_Ceramic_Outer_Coat")
            .expect("TBC body summary");
        let core = sol
            .body_summaries
            .iter()
            .find(|b| b.name == "Airfoil_Core_Inconel718")
            .expect("Inconel core summary");
        let root = sol
            .body_summaries
            .iter()
            .find(|b| b.name == "Blade_Root_Platform")
            .expect("Blade root summary");
        assert!(
            tbc.t_max_k > core.t_mean_k + 80.0,
            "YSZ TBC outer surface ({:.1}K) should shield cooler Inconel core ({:.1}K)",
            tbc.t_max_k,
            core.t_mean_k
        );
        assert!(
            root.t_min_k < 800.0,
            "Cooled rotor disk root ({:.1}K) should stay cool",
            root.t_min_k
        );
        assert_eq!(sol.probe_readings.len(), 4);
    }

    /// Curved bodies are gridded as staircases; the surface must not be hotter than its heat source.
    #[test]
    fn surface_temperatures_stay_within_the_temperatures_that_drive_them() {
        for resolution in [20, 40] {
            let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::InsulatedSteamPipe);
            scene.transient_duration_s = 0.0;
            scene.grid_resolution = resolution;
            let hottest = scene
                .bodies
                .iter()
                .filter_map(|b| b.fixed_temperature_k)
                .fold(f64::NEG_INFINITY, f64::max);
            let sol = solve_thermal_3d(&scene).unwrap();
            let surface = |t: &[f32]| {
                t.iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
                        (lo.min(v as f64), hi.max(v as f64))
                    })
            };
            let (lo, hi) = surface(&sol.vertex_temps_k);
            assert!(
                hi <= hottest + 0.01 && lo >= scene.t_ambient_k - 5.0,
                "resolution {resolution}: surface {lo:.2}..{hi:.2} K, source {hottest:.2} K"
            );
        }
    }
}
