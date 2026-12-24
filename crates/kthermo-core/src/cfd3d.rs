//! True 3D Incompressible Navier-Stokes CFD Solver with Boussinesq Thermal Buoyancy:
//! - Solves 3D momentum `(u, v, w)` on a staggered grid with van Leer advection + viscous + WALE
//!   sub-grid diffusion
//! - Solves Boussinesq buoyancy force `f_z = g * beta * (T - T_ref)` for genuine natural convection plumes
//! - Enforces divergence-free continuity (`div u = 0`) via 3D Pressure Poisson Equation (multigrid-PCG)
//! - Solves 3D fluid advection-diffusion energy equation coupled to heated solid walls
//! - Produces real 3D RK2 streamlines (`CfdStreamline`) showing eddies, fin bypass & rising plumes!

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cfd_channel::{CfdFlowAxis, CfdStreamPoint, CfdStreamline};
use crate::solver3d::ThermalSolution3D;

/// Configuration for the full 3D Navier-Stokes + Boussinesq Natural Convection solver.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Cfd3DConfig {
    /// Flow axis for forced/mixed convection (`inlet_velocity_m_s == 0.0` runs pure natural convection!).
    pub axis: CfdFlowAxis,
    /// Forced inlet velocity `[m/s]` (`0.0` = pure buoyancy-driven natural convection).
    pub inlet_velocity_m_s: f64,
    /// Enable Boussinesq thermal buoyancy (`g * beta * (T - T_amb)` along `+Z`).
    pub enable_buoyancy: bool,
    /// Ambient / inlet fluid temperature `[K]`.
    pub t_inlet_k: f64,
    /// Kinematic viscosity `[m²/s]` (default air ~1.6e-5).
    pub nu_m2_s: f64,
    /// Thermal diffusivity `[m²/s]` (default air ~2.2e-5).
    pub alpha_m2_s: f64,
    /// Fluid density `[kg/m³]` (default air ~1.18).
    pub rho_kg_m3: f64,
    /// Thermal expansion coefficient `beta` `[1/K]` (ideal gas `1 / T_inlet`).
    pub beta_1_k: f64,
    /// Time horizon: `7` steps span one domain flow-through time (default `28` = 4 flow-throughs). Each
    /// step is subdivided into as many CFL-limited time steps as stability needs, and the march stops
    /// early once the flow is steady.
    pub n_steps: usize,
}

/// `Cfd3DConfig::n_steps` that make up one domain flow-through time.
const STEPS_PER_FLOW_THROUGH: f64 = 7.0;

impl Default for Cfd3DConfig {
    fn default() -> Self {
        Self {
            axis: CfdFlowAxis::PosX,
            inlet_velocity_m_s: 2.0,
            enable_buoyancy: true,
            t_inlet_k: 298.15,
            nu_m2_s: 1.65e-5,
            alpha_m2_s: 2.30e-5,
            rho_kg_m3: 1.18,
            beta_1_k: 1.0 / 298.15,
            n_steps: 28,
        }
    }
}

/// Complete 3D Navier-Stokes fluid velocity, pressure, temperature & streamline solution.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Cfd3DSolution {
    pub dims: [usize; 3],
    pub grid_min: [f32; 3],
    pub grid_max: [f32; 3],
    pub cell_size: [f32; 3],
    /// Fluid velocity components `[u, v, w]` [m/s] per grid cell (`0` inside solid obstacles).
    pub velocity_m_s: Vec<[f32; 3]>,
    /// Gauge pressure `[Pa]` per fluid cell.
    pub pressure_pa: Vec<f32>,
    /// Fluid temperature `[K]` per cell.
    pub temp_k: Vec<f32>,
    pub max_speed_m_s: f64,
    pub max_buoyancy_w_m_s: f64,
    pub pressure_drop_pa: f64,
    pub max_divergence: f64,
    /// Hottest fluid leaving the domain `[°C]`.
    pub t_outlet_max_c: f64,
    pub streamlines: Vec<CfdStreamline>,
    /// `true` when the flow settled before the time horizon set by `n_steps`; otherwise the fields are the
    /// time average of an unsteady (or not yet developed) flow.
    #[serde(default)]
    pub converged: bool,
    /// Internal CFL-limited time steps taken.
    #[serde(default)]
    pub time_steps: usize,
    /// Physical time simulated `[s]`.
    #[serde(default)]
    pub simulated_time_s: f64,
    /// Simulated time in units of the domain flow-through time.
    #[serde(default)]
    pub flow_through_times: f64,
    /// Air entering through all boundary faces `[kg/s]`.
    #[serde(default)]
    pub mass_flow_in_kg_s: f64,
    /// Air leaving through all boundary faces `[kg/s]`.
    #[serde(default)]
    pub mass_flow_out_kg_s: f64,
    /// Flow-weighted mean temperature of the leaving fluid `[°C]`.
    #[serde(default)]
    pub t_outlet_mean_c: f64,
}

/// Largest number of body cells per horizontal axis on the flow grid.
const MAX_BODY_CELLS: usize = 40;
/// Time steps after which a march is stopped even if its time horizon is not reached.
const MAX_MARCH_STEPS: usize = 4000;

/// Solves 3D incompressible Navier-Stokes with Boussinesq buoyancy over a padded fluid enclosure
/// surrounding the solved 3D thermal assembly.
///
/// Forced flow enters through the upstream side, leaves through the downstream side and the open top;
/// the two lateral sides and the floor are slip planes. Without forced flow every side but the floor is
/// open, so a plume entrains air evenly from all around.
pub fn solve_cfd_3d_navier_stokes(
    sol: &ThermalSolution3D,
    cfg: &Cfd3DConfig,
) -> Result<Cfd3DSolution, String> {
    let sn = sol.dims;
    if sn.contains(&0) || sol.grid_temps_k.len() < sn[0] * sn[1] * sn[2] {
        return Err("3D CFD 해석에 사용할 온도장 격자가 비어 있습니다.".into());
    }
    let inputs = [
        cfg.inlet_velocity_m_s,
        cfg.t_inlet_k,
        cfg.nu_m2_s,
        cfg.alpha_m2_s,
        cfg.rho_kg_m3,
        cfg.beta_1_k,
    ];
    if inputs.iter().any(|v| !v.is_finite()) {
        return Err("3D CFD 입력값이 유한한 수가 아닙니다.".into());
    }
    let ext = [0, 1, 2].map(|d| ((sol.grid_max[d] - sol.grid_min[d]) as f64).max(1e-4));

    // Body grid: the thermal voxels themselves, merged only beyond `MAX_BODY_CELLS`. Along Z the voxels
    // are merged until they are not much thinner than wide (very flat cells only cost time steps).
    let [bnx, bny] = [0, 1].map(|d| sn[d].div_ceil(sn[d].div_ceil(MAX_BODY_CELLS)).max(4));
    let h_xy = (ext[0] / bnx as f64).min(ext[1] / bny as f64);
    let bnz = sn[2].min((ext[2] / (0.45 * h_xy)).ceil() as usize).max(4);
    let bn = [bnx, bny, bnz];
    let h = [0, 1, 2].map(|d| ext[d] / bn[d] as f64);

    // Clear air around the assembly as fixed fractions of its size, so the blockage of the flow does not
    // change with the grid: 15 % on every side, one cell below, and enough headroom for a plume.
    let headroom = (0.35 * ext[0].max(ext[1])).max(0.5 * ext[2]);
    let beside = |d: usize| ((0.15 * ext[d] / h[d]).round() as usize).max(3);
    let pad_lo = [beside(0), beside(1), 1];
    let pad_hi = [
        beside(0),
        beside(1),
        ((headroom / h[2]).round() as usize).clamp(5, 24),
    ];
    let n = [0, 1, 2].map(|d| bn[d] + pad_lo[d] + pad_hi[d]);
    let n_tot = n[0] * n[1] * n[2];
    let idx = |ix: usize, iy: usize, iz: usize| ix + n[0] * (iy + n[1] * iz);

    let t_in = cfg.t_inlet_k;
    let mut solid = vec![false; n_tot];
    let mut wall_t = vec![f64::NAN; n_tot];
    let mut t_wall_max = t_in;
    let span = |d: usize, i: usize| {
        let lo = i * sn[d] / bn[d];
        (
            lo,
            ((i + 1) * sn[d])
                .div_ceil(bn[d])
                .clamp(lo + 1, sn[d].max(lo + 1)),
        )
    };
    for iz in 0..bn[2] {
        for iy in 0..bn[1] {
            for ix in 0..bn[0] {
                // Solid if at least half of the covered voxels are; wall temperature is their mean
                let (mut cnt, mut hit, mut sum) = (0usize, 0usize, 0.0);
                let (rx, ry, rz) = (span(0, ix), span(1, iy), span(2, iz));
                for kz in rz.0..rz.1.min(sn[2]) {
                    for ky in ry.0..ry.1.min(sn[1]) {
                        for kx in rx.0..rx.1.min(sn[0]) {
                            cnt += 1;
                            let tk = sol.grid_temps_k[kx + sn[0] * (ky + sn[1] * kz)];
                            if tk.is_finite() {
                                hit += 1;
                                sum += tk as f64;
                            }
                        }
                    }
                }
                if hit > 0 && 2 * hit >= cnt {
                    let g = idx(ix + pad_lo[0], iy + pad_lo[1], iz + pad_lo[2]);
                    solid[g] = true;
                    wall_t[g] = sum / hit as f64;
                    t_wall_max = t_wall_max.max(wall_t[g]);
                }
            }
        }
    }
    if solid.iter().filter(|s| !**s).count() < 8 {
        return Err("3D CFD 해석을 위한 열린 유체 셀이 부족합니다.".into());
    }

    let u_in = if cfg.inlet_velocity_m_s > 1e-6 {
        cfg.inlet_velocity_m_s
    } else {
        0.0
    };
    let (stream, reversed) = (usize::from(cfg.axis.is_y_axis()), cfg.axis.is_reversed());
    let mut side = [NsSide::Open; 6];
    side[4] = NsSide::Slip;
    if u_in > 0.0 {
        let cross = 1 - stream;
        side[2 * cross] = NsSide::Slip;
        side[2 * cross + 1] = NsSide::Slip;
        side[2 * stream + usize::from(reversed)] = NsSide::Inlet(u_in);
    }
    let g_beta = if cfg.enable_buoyancy {
        9.81 * cfg.beta_1_k.max(0.0)
    } else {
        0.0
    };
    let u_buoy = (g_beta * (t_wall_max - t_in).max(0.0) * ext[2]).sqrt();
    let u_ref = u_in.max(u_buoy).max(1e-3);
    let length = if u_in > 0.0 {
        n[stream] as f64 * h[stream]
    } else {
        n[2] as f64 * h[2]
    };
    let t_ref = length / u_ref;

    let ns = NsProblem {
        n,
        h,
        solid,
        wall_t,
        side,
        nu: cfg.nu_m2_s.max(1e-9),
        alpha: cfg.alpha_m2_s.max(1e-9),
        g_beta,
        t_in,
    };
    let mut st = ns.init();
    let horizon = t_ref * cfg.n_steps.clamp(4, 400) as f64 / STEPS_PER_FLOW_THROUGH;
    let run = ns.march(&mut st, horizon, u_ref, t_ref, MAX_MARCH_STEPS);

    // ----- Reported fields and integral quantities -----
    let rho = cfg.rho_kg_m3.max(1e-9);
    let mut velocity_m_s = vec![[0.0_f32; 3]; n_tot];
    let mut pressure_pa = vec![0.0_f32; n_tot];
    let mut temp_k = vec![t_in as f32; n_tot];
    let (mut max_speed, mut max_w, mut max_div) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut p_plane = [(0.0_f64, 0usize); 2];
    for iz in 0..n[2] {
        for iy in 0..n[1] {
            for ix in 0..n[0] {
                let g = idx(ix, iy, iz);
                if ns.solid[g] {
                    temp_k[g] = ns.wall_t[g] as f32;
                    continue;
                }
                let c = ns.gi(&st, ix, iy, iz);
                let v = [0, 1, 2].map(|d| 0.5 * (st.vel[d][c] + st.vel[d][c + st.st[d]]));
                max_speed = max_speed.max((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
                max_w = max_w.max(v[2]);
                max_div = max_div.max(ns.divergence(&st, c).abs());
                velocity_m_s[g] = v.map(|x| x as f32);
                pressure_pa[g] = (rho * st.p[c]) as f32;
                temp_k[g] = st.t[c] as f32;
                let pos = [ix, iy][stream];
                for (slot, at) in [(0, 0), (1, n[stream] - 1)] {
                    if pos == at {
                        p_plane[slot].0 += rho * st.p[c];
                        p_plane[slot].1 += 1;
                    }
                }
            }
        }
    }
    if !max_speed.is_finite() {
        return Err("3D CFD 해석이 발산했습니다. 입구 풍속과 물성값을 확인하세요.".into());
    }
    let p_mean = p_plane.map(|(sum, cnt)| sum / cnt.max(1) as f64);
    let dp = if reversed {
        p_mean[1] - p_mean[0]
    } else {
        p_mean[0] - p_mean[1]
    };

    let (mut q_in, mut q_out, mut qt_out, mut t_out_max) = (0.0, 0.0, 0.0, t_in);
    ns.for_boundary_faces(&st, |d, hi, c, face| {
        let area = h[0] * h[1] * h[2] / h[d];
        let q = st.vel[d][face] * area * if hi { 1.0 } else { -1.0 };
        if q > 0.0 {
            q_out += q;
            qt_out += q * st.t[c];
            t_out_max = t_out_max.max(st.t[c]);
        } else {
            q_in -= q;
        }
    });

    let grid_min = [0, 1, 2].map(|d| sol.grid_min[d] - pad_lo[d] as f32 * h[d] as f32);
    let cell_size = h.map(|v| v as f32);
    let grid_max = [0, 1, 2].map(|d| grid_min[d] + n[d] as f32 * cell_size[d]);
    let streamlines = trace_3d_cfd_streamlines(
        n,
        grid_min,
        cell_size,
        &ns.solid,
        &velocity_m_s,
        &temp_k,
        cfg,
    );

    Ok(Cfd3DSolution {
        dims: n,
        grid_min,
        grid_max,
        cell_size,
        velocity_m_s,
        pressure_pa,
        temp_k,
        max_speed_m_s: max_speed,
        max_buoyancy_w_m_s: max_w,
        pressure_drop_pa: dp,
        max_divergence: max_div,
        t_outlet_max_c: t_out_max - 273.15,
        streamlines,
        converged: run.converged,
        time_steps: run.steps,
        simulated_time_s: run.time_s,
        flow_through_times: run.time_s / t_ref,
        mass_flow_in_kg_s: rho * q_in,
        mass_flow_out_kg_s: rho * q_out,
        t_outlet_mean_c: if q_out > 0.0 { qt_out / q_out } else { t_in } - 273.15,
    })
}

// ===========================================================================
// Navier-Stokes core: staggered (MAC) grid, exact discrete projection
// ===========================================================================

/// Condition on one side of the fluid box (`-X, +X, -Y, +Y, -Z, +Z`).
#[derive(Clone, Copy, Debug, PartialEq)]
enum NsSide {
    /// Prescribed normal velocity into the domain `[m/s]`, fluid at `t_in`.
    Inlet(f64),
    /// Open to still ambient fluid: total pressure `0` for inflow, static pressure `0` for outflow.
    Open,
    /// Free-slip adiabatic plane (zero normal velocity, zero shear).
    Slip,
}

/// Ghost layers around the interior cells (two, so limited slopes never leave the arrays).
const GHOST: usize = 2;
/// WALE sub-grid constant `C_w^2` (Nicoud & Ducros 1999, `C_w = 0.325`). The model vanishes in pure
/// shear, so laminar channel flow keeps its molecular viscosity.
const WALE_CW2: f64 = 0.325 * 0.325;
/// Largest cell Courant number of the implicit march.
const COURANT: f64 = 8.0;
/// Steady state: largest RMS change of velocity and temperature per flow-through time, relative to the
/// reference velocity and the largest temperature difference.
const STEADY_TOL: f64 = 1e-3;
/// Turbulent Prandtl number of the sub-grid heat flux.
const PRANDTL_T: f64 = 0.9;

/// Problem definition in interior cell indexing `ix + nx * (iy + ny * iz)`.
struct NsProblem {
    n: [usize; 3],
    h: [f64; 3],
    solid: Vec<bool>,
    /// Wall temperature of solid cells `[K]`; `NaN` marks an adiabatic solid.
    wall_t: Vec<f64>,
    side: [NsSide; 6],
    nu: f64,
    alpha: f64,
    /// `g * beta` `[m/(s² K)]` acting along `+Z`; `0` disables buoyancy.
    g_beta: f64,
    t_in: f64,
}

/// Marching state. Face velocities are stored at the lower face of each cell; pressure is kinematic
/// (`p / rho`, `[m²/s²]`).
struct NsState {
    /// Strides of one step along X, Y, Z in the ghosted arrays.
    st: [usize; 3],
    len: usize,
    fluid: Vec<bool>,
    solid: Vec<bool>,
    /// Solid cells without a wall temperature.
    adiabatic: Vec<bool>,
    vel: [Vec<f64>; 3],
    star: [Vec<f64>; 3],
    /// Face kind per direction: `0` fixed value, `1` interior fluid-fluid, `2` open boundary.
    kind: [Vec<u8>; 3],
    p: Vec<f64>,
    t: Vec<f64>,
    nu_t: Vec<f64>,
    /// Pressure on open boundary faces, stored at the boundary cell.
    p_open: Vec<OpenFace>,
    /// Implicit stencils, one set per velocity component (temperature reuses the first).
    stencil: [Vec<Stencil>; 3],
    mg: PressureMg,
}

/// Face of an open boundary: axis, side, inner cell and prescribed kinematic pressure.
#[derive(Clone, Copy)]
struct OpenFace {
    d: usize,
    hi: bool,
    cell: usize,
    face: usize,
    p: f64,
}

/// Row `diag * q = sum(nb * q_nb) + rhs`, neighbours ordered `-X, +X, -Y, +Y, -Z, +Z`; `diag = 0` marks
/// values that are not solved for.
#[derive(Clone, Copy, Default)]
struct Stencil {
    nb: [f64; 6],
    diag: f64,
    rhs: f64,
}

/// Weighted sum of the solution fields (`time` = total weight), or a copy of them.
struct Snapshot {
    vel: [Vec<f64>; 3],
    p: Vec<f64>,
    t: Vec<f64>,
    time: f64,
}

impl Snapshot {
    fn zero(len: usize) -> Self {
        Self {
            vel: [(); 3].map(|_| vec![0.0; len]),
            p: vec![0.0; len],
            t: vec![0.0; len],
            time: 0.0,
        }
    }

    fn add(&mut self, s: &NsState, weight: f64) {
        let fields = self.vel.iter_mut().chain([&mut self.p, &mut self.t]);
        for (sum, field) in fields.zip(s.vel.iter().chain([&s.p, &s.t])) {
            for (m, v) in sum.iter_mut().zip(field) {
                *m += weight * v;
            }
        }
        self.time += weight;
    }

    /// Writes the weighted mean back into the state.
    fn store(&self, s: &mut NsState) {
        let fields = s.vel.iter_mut().chain([&mut s.p, &mut s.t]);
        for (field, sum) in fields.zip(self.vel.iter().chain([&self.p, &self.t])) {
            for (v, m) in field.iter_mut().zip(sum) {
                *v = m / self.time;
            }
        }
    }
}

/// Summary of one march.
struct NsMarch {
    steps: usize,
    time_s: f64,
    converged: bool,
}

/// van Leer limited value at a face with advecting velocity `a`; `ll, l | r, rr` are the four cell
/// values around the face along the flow direction.
#[inline(always)]
fn van_leer_face(a: f64, ll: f64, l: f64, r: f64, rr: f64) -> f64 {
    let (up2, up, down) = if a >= 0.0 { (ll, l, r) } else { (rr, r, l) };
    let s1 = up - up2;
    let s2 = down - up;
    let prod = s1 * s2;
    if prod > 0.0 {
        up + prod / (s1 + s2)
    } else {
        up
    }
}

impl NsProblem {
    fn init(&self) -> NsState {
        let [nx, ny, nz] = self.n;
        let sx = nx + 2 * GHOST;
        let sxy = sx * (ny + 2 * GHOST);
        let len = sxy * (nz + 2 * GHOST);
        let st = [1, sx, sxy];
        let mut fluid = vec![false; len];
        let mut solid = vec![false; len];
        let mut adiabatic = vec![false; len];
        let mut t = vec![self.t_in; len];
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let g = ix + nx * (iy + ny * iz);
                    let c = (ix + GHOST) + sx * (iy + GHOST) + sxy * (iz + GHOST);
                    solid[c] = self.solid[g];
                    fluid[c] = !self.solid[g];
                    if self.solid[g] && self.wall_t[g].is_finite() {
                        t[c] = self.wall_t[g];
                    } else {
                        adiabatic[c] = self.solid[g];
                    }
                }
            }
        }

        let mut kind = [vec![0u8; len], vec![0u8; len], vec![0u8; len]];
        let mut vel = [vec![0.0; len], vec![0.0; len], vec![0.0; len]];
        let mut st_mg = PressureMg::level0(self.n, self.h);
        let mut p_open = Vec::new();
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let c = (ix + GHOST) + sx * (iy + GHOST) + sxy * (iz + GHOST);
                    if !fluid[c] {
                        continue;
                    }
                    let unknown = st_mg.levels[0].idx(ix, iy, iz);
                    st_mg.map.push((c, unknown));
                    for (d, pos) in [ix, iy, iz].into_iter().enumerate() {
                        if pos > 0 && fluid[c - st[d]] {
                            kind[d][c] = 1;
                            st_mg.link(d, [ix, iy, iz]);
                        }
                        // Boundary faces: lower face of the first cell, lower face of the ghost
                        // cell above the last one.
                        for (hi, face) in [(false, c), (true, c + st[d])] {
                            let at_edge = if hi { pos + 1 == self.n[d] } else { pos == 0 };
                            if !at_edge {
                                continue;
                            }
                            match self.side[2 * d + usize::from(hi)] {
                                NsSide::Inlet(v) => vel[d][face] = if hi { -v } else { v },
                                NsSide::Open => {
                                    kind[d][face] = 2;
                                    st_mg.open(d, [ix, iy, iz]);
                                    p_open.push(OpenFace {
                                        d,
                                        hi,
                                        cell: c,
                                        face,
                                        p: 0.0,
                                    });
                                }
                                NsSide::Slip => {}
                            }
                        }
                    }
                }
            }
        }

        NsState {
            st,
            len,
            star: vel.clone(),
            fluid,
            solid,
            adiabatic,
            vel,
            kind,
            p: vec![0.0; len],
            t,
            nu_t: vec![0.0; len],
            p_open,
            stencil: [(); 3].map(|_| vec![Stencil::default(); len]),
            mg: st_mg.finish(),
        }
    }

    /// Ghosted index of an interior cell.
    fn gi(&self, s: &NsState, ix: usize, iy: usize, iz: usize) -> usize {
        (ix + GHOST) + s.st[1] * (iy + GHOST) + s.st[2] * (iz + GHOST)
    }

    /// Calls `f(d, high_side, cell, face)` for every boundary face whose inner cell is fluid.
    fn for_boundary_faces(&self, s: &NsState, mut f: impl FnMut(usize, bool, usize, usize)) {
        for d in 0..3 {
            let (a, b) = ((d + 1) % 3, (d + 2) % 3);
            for hi in [false, true] {
                for ib in 0..self.n[b] {
                    for ia in 0..self.n[a] {
                        let mut ijk = [0; 3];
                        ijk[a] = ia;
                        ijk[b] = ib;
                        ijk[d] = if hi { self.n[d] - 1 } else { 0 };
                        let c = self.gi(s, ijk[0], ijk[1], ijk[2]);
                        if s.fluid[c] {
                            f(d, hi, c, if hi { c + s.st[d] } else { c });
                        }
                    }
                }
            }
        }
    }

    /// Fills the ghost layers: tangential velocity and temperature carried by the fluid that crosses
    /// each side (still ambient fluid for inflow, zero gradient otherwise).
    fn fill_ghosts(&self, s: &mut NsState) {
        let [nx, ny, nz] = self.n;
        let dims = [nx + 2 * GHOST, ny + 2 * GHOST, nz + 2 * GHOST];
        for d in 0..3 {
            let (a, b) = ((d + 1) % 3, (d + 2) % 3);
            let sd = s.st[d];
            for hi in [false, true] {
                let side = self.side[2 * d + usize::from(hi)];
                for ib in 0..dims[b] {
                    for ia in 0..dims[a] {
                        let base = ia * s.st[a] + ib * s.st[b];
                        let (inner, face) = if hi {
                            let c = base + (GHOST + self.n[d] - 1) * sd;
                            (c, c + sd)
                        } else {
                            let c = base + GHOST * sd;
                            (c, c)
                        };
                        let vn = s.vel[d][face] * if hi { -1.0 } else { 1.0 };
                        let inflow = side != NsSide::Slip && vn > 0.0;
                        for layer in 1..=GHOST {
                            let g = if hi {
                                inner + layer * sd
                            } else {
                                inner - layer * sd
                            };
                            for e in [a, b] {
                                s.vel[e][g] = if inflow { 0.0 } else { s.vel[e][inner] };
                            }
                            s.t[g] = if inflow || !s.fluid[inner] {
                                self.t_in
                            } else {
                                s.t[inner]
                            };
                            // Normal component beyond the boundary face (only read by limiters)
                            if hi {
                                if layer < GHOST {
                                    s.vel[d][face + layer * sd] = s.vel[d][face];
                                }
                            } else {
                                s.vel[d][face - layer * sd] = s.vel[d][face];
                            }
                        }
                    }
                }
            }
        }
    }

    /// WALE sub-grid viscosity from cell-centred velocity gradients.
    fn update_eddy_viscosity(&self, s: &mut NsState) {
        let [nx, ny, nz] = self.n;
        let delta2 = (self.h[0] * self.h[1] * self.h[2]).powf(2.0 / 3.0);
        let (st, vel, solid, fluid) = (s.st, &s.vel, &s.solid, &s.fluid);
        let center = |e: usize, c: usize| 0.5 * (vel[e][c] + vel[e][c + st[e]]);
        s.nu_t
            .par_chunks_mut(st[2])
            .enumerate()
            .filter(|(k, _)| *k >= GHOST && *k < GHOST + nz)
            .for_each(|(k, plane)| {
                for j in GHOST..GHOST + ny {
                    for i in GHOST..GHOST + nx {
                        let o = i + st[1] * j;
                        let c = o + st[2] * k;
                        if !fluid[c] {
                            continue;
                        }
                        // g[e][d] = d(u_e)/d(x_d)
                        let mut g = [[0.0_f64; 3]; 3];
                        for (e, row) in g.iter_mut().enumerate() {
                            let uc = center(e, c);
                            for (d, ged) in row.iter_mut().enumerate() {
                                if d == e {
                                    *ged = (vel[e][c + st[e]] - vel[e][c]) / self.h[e];
                                    continue;
                                }
                                let (cm, cp) = (c - st[d], c + st[d]);
                                let um = if solid[cm] { -uc } else { center(e, cm) };
                                let up = if solid[cp] { -uc } else { center(e, cp) };
                                *ged = (up - um) / (2.0 * self.h[d]);
                            }
                        }
                        let mut g2 = [[0.0_f64; 3]; 3];
                        for (a, row) in g2.iter_mut().enumerate() {
                            for (b, v) in row.iter_mut().enumerate() {
                                *v = (0..3).map(|m| g[a][m] * g[m][b]).sum();
                            }
                        }
                        let tr = (g2[0][0] + g2[1][1] + g2[2][2]) / 3.0;
                        let (mut ss, mut dd) = (0.0, 0.0);
                        for a in 0..3 {
                            for b in 0..3 {
                                let sab = 0.5 * (g[a][b] + g[b][a]);
                                let sd =
                                    0.5 * (g2[a][b] + g2[b][a]) - if a == b { tr } else { 0.0 };
                                ss += sab * sab;
                                dd += sd * sd;
                            }
                        }
                        // nu_t = (C_w delta)^2 dd^(3/2) / (ss^(5/2) + dd^(5/4))
                        let dd_half = dd.sqrt();
                        let den = ss * ss * ss.sqrt() + dd * dd_half.sqrt();
                        plane[o] = if den > 1e-30 {
                            WALE_CW2 * delta2 * dd * dd_half / den
                        } else {
                            0.0
                        };
                    }
                }
            });
    }

    /// Time step for a cell Courant number of `COURANT`, also resolving the buoyant acceleration.
    fn time_step(&self, s: &NsState) -> f64 {
        let worst = (0..s.len)
            .into_par_iter()
            .filter(|&c| s.fluid[c])
            .map(|c| {
                (0..3)
                    .map(|d| s.vel[d][c].abs().max(s.vel[d][c + s.st[d]].abs()) / self.h[d])
                    .sum()
            })
            .reduce(|| 0.0, f64::max);
        let mut dt = COURANT / f64::max(worst, 1e-9);
        if self.g_beta > 0.0 {
            // Hot walls count too: they drive the flow from the first step on
            let dt_max =
                s.t.iter()
                    .fold(1.0_f64, |m, t| m.max((t - self.t_in).abs()));
            dt = dt.min((self.h[2] / (self.g_beta * dt_max)).sqrt());
        }
        dt
    }

    /// Red-black Gauss-Seidel sweeps on `q` for the stencil rows with `diag > 0`.
    fn relax(&self, st: [usize; 3], rows: &[Stencil], q: &mut [f64], sweeps: usize) {
        let [nx, ny, nz] = self.n;
        let [_, sy, sz] = st;
        for half in 0..2 * sweeps {
            for k in GHOST..GHOST + nz {
                for j in GHOST..GHOST + ny {
                    let row = sy * j + sz * k;
                    let mut i = GHOST + ((half + j + k) & 1);
                    while i < GHOST + nx {
                        let c = row + i;
                        let a = &rows[c];
                        if a.diag > 0.0 {
                            q[c] = (a.nb[0] * q[c - 1]
                                + a.nb[1] * q[c + 1]
                                + a.nb[2] * q[c - sy]
                                + a.nb[3] * q[c + sy]
                                + a.nb[4] * q[c - sz]
                                + a.nb[5] * q[c + sz]
                                + a.rhs)
                                / a.diag;
                        }
                        i += 2;
                    }
                }
            }
        }
    }

    /// Momentum predictor: implicit upwind advection and diffusion, van Leer correction and pressure
    /// gradient from the previous step, Boussinesq buoyancy. A steady state of the march is therefore
    /// a second-order solution that does not depend on the time step.
    fn predict(&self, s: &mut NsState, dt: f64) {
        let [nx, ny, nz] = self.n;
        let st = s.st;
        let (vel, kind, solid) = (&s.vel, &s.kind, &s.solid);
        let (nu_t, temp, p) = (&s.nu_t, &s.t, &s.p);
        s.star
            .par_iter_mut()
            .zip(s.stencil.par_iter_mut())
            .enumerate()
            .for_each(|(d, (star, rows))| {
                let q = &vel[d];
                let sd = st[d];
                rows.par_chunks_mut(st[2])
                    .enumerate()
                    .filter(|(k, _)| *k >= GHOST && *k < GHOST + nz)
                    .for_each(|(k, plane)| {
                        for j in GHOST..GHOST + ny {
                            for i in GHOST..GHOST + nx {
                                let o = i + st[1] * j;
                                let c = o + st[2] * k;
                                if kind[d][c] != 1 {
                                    plane[o].diag = 0.0;
                                    continue;
                                }
                                let qc = q[c];
                                let mut a = Stencil {
                                    diag: 1.0 / dt,
                                    rhs: qc / dt - (p[c] - p[c - sd]) / self.h[d],
                                    ..Stencil::default()
                                };
                                for e in 0..3 {
                                    let se = st[e];
                                    let ve = &vel[e];
                                    // Advecting velocity and viscosity on both control-volume faces;
                                    // `None` = no-slip wall half a cell away.
                                    let (am, ap, nm, np) = if e == d {
                                        (
                                            0.5 * (q[c - sd] + qc),
                                            0.5 * (qc + q[c + sd]),
                                            Some(nu_t[c - sd]),
                                            Some(nu_t[c]),
                                        )
                                    } else {
                                        let own = nu_t[c] + nu_t[c - sd];
                                        let edge = |n: usize| {
                                            (!(solid[n] && solid[n - sd]))
                                                .then(|| 0.25 * (own + nu_t[n] + nu_t[n - sd]))
                                        };
                                        (
                                            0.5 * (ve[c - sd] + ve[c]),
                                            0.5 * (ve[c - sd + se] + ve[c + se]),
                                            edge(c - se),
                                            edge(c + se),
                                        )
                                    };
                                    let inv = 1.0 / self.h[e];
                                    let mut couple =
                                        |slot: usize, inward: f64, nt: Option<f64>| match nt {
                                            Some(nt) => {
                                                let g = inward.max(0.0) * inv
                                                    + (self.nu + nt) * inv * inv;
                                                a.nb[slot] = g;
                                                a.diag += g;
                                            }
                                            None => a.diag += 2.0 * self.nu * inv * inv,
                                        };
                                    couple(2 * e, am, nm);
                                    couple(2 * e + 1, -ap, np);
                                    // van Leer minus upwind face values
                                    let (qm, qp) = (q[c - se], q[c + se]);
                                    let fm = van_leer_face(am, q[c - 2 * se], qm, qc, qp)
                                        - if am >= 0.0 { qm } else { qc };
                                    let fp = van_leer_face(ap, qm, qc, qp, q[c + 2 * se])
                                        - if ap >= 0.0 { qc } else { qp };
                                    a.rhs += (am * fm - ap * fp) * inv;
                                }
                                if d == 2 && self.g_beta > 0.0 {
                                    a.rhs +=
                                        self.g_beta * (0.5 * (temp[c] + temp[c - sd]) - self.t_in);
                                }
                                plane[o] = a;
                            }
                        }
                    });
                star.copy_from_slice(q);
                self.relax(st, rows, star, 3);
            });

        // Open faces: convected by their upwind neighbour, driven by the prescribed ambient pressure
        for f in &mut s.p_open {
            let (v, sgn) = (s.vel[f.d][f.face], if f.hi { 1.0 } else { -1.0 });
            let out = v * sgn;
            // Entering fluid starts from rest: total pressure 0 (relaxed, it lags by one step)
            let head = if out < 0.0 { -0.5 * v * v } else { 0.0 };
            f.p += 0.5 * (head - f.p);
            let c = dt * out.max(0.0) / self.h[f.d];
            let up = if f.hi {
                f.face - st[f.d]
            } else {
                f.face + st[f.d]
            };
            let push = sgn * 2.0 * (f.p - s.p[f.cell]) / self.h[f.d];
            s.star[f.d][f.face] = (v + c * s.star[f.d][up] - dt * push) / (1.0 + c);
        }
    }

    /// Projects `star` onto the discretely divergence-free space and adds the correction to the
    /// pressure. Stops when the divergence has dropped by `rel` or below `abs * u_ref / h`.
    fn project(&self, s: &mut NsState, dt: f64, u_ref: f64, rel: f64, abs: f64, max_iter: usize) {
        let vol = self.h[0] * self.h[1] * self.h[2];
        let h_min = self.h.iter().copied().fold(f64::INFINITY, f64::min);
        let mut rhs = std::mem::take(&mut s.mg.rhs);
        let mut phi = std::mem::take(&mut s.mg.x);
        phi.fill(0.0);
        for &(c, m) in &s.mg.map {
            rhs[m] = -(0..3)
                .map(|d| (s.star[d][c + s.st[d]] - s.star[d][c]) / self.h[d])
                .sum::<f64>()
                * vol
                / dt;
        }
        s.mg.solve(
            &rhs,
            &mut phi,
            rel,
            abs * u_ref / h_min * vol / dt,
            max_iter,
        );
        let strides = s.mg.levels[0].st;
        for &(c, m) in &s.mg.map {
            s.p[c] += phi[m];
            for d in 0..3 {
                if s.kind[d][c] == 1 {
                    s.vel[d][c] = s.star[d][c] - dt * (phi[m] - phi[m - strides[d]]) / self.h[d];
                }
            }
        }
        for f in &s.p_open {
            let (ix, iy, iz) = self.ijk(s, f.cell);
            let grad = -2.0 * phi[s.mg.levels[0].idx(ix, iy, iz)] / self.h[f.d];
            s.vel[f.d][f.face] = s.star[f.d][f.face] - dt * if f.hi { grad } else { -grad };
        }
        s.mg.rhs = rhs;
        s.mg.x = phi;
    }

    fn ijk(&self, s: &NsState, c: usize) -> (usize, usize, usize) {
        (
            c % s.st[1] - GHOST,
            c % s.st[2] / s.st[1] - GHOST,
            c / s.st[2] - GHOST,
        )
    }

    /// Energy step: implicit upwind advection and conduction with lagged van Leer correction, isothermal
    /// walls half a cell away. Face values are taken relative to the cell, which is the conservative form
    /// for a divergence-free velocity and keeps projection round-off off the absolute temperature.
    fn advance_temperature(&self, s: &mut NsState, dt: f64) {
        let [nx, ny, nz] = self.n;
        let st = s.st;
        let (vel, t, nu_t) = (&s.vel, &s.t, &s.nu_t);
        let (fluid, solid, adiabatic) = (&s.fluid, &s.solid, &s.adiabatic);
        // Value for the limiter: an adiabatic solid has none, which switches to plain upwind
        let lim = |i: usize| if adiabatic[i] { f64::NAN } else { t[i] };
        let rows = &mut s.stencil[0];
        rows.par_chunks_mut(st[2])
            .enumerate()
            .filter(|(k, _)| *k >= GHOST && *k < GHOST + nz)
            .for_each(|(k, plane)| {
                for j in GHOST..GHOST + ny {
                    for i in GHOST..GHOST + nx {
                        let o = i + st[1] * j;
                        let c = o + st[2] * k;
                        if !fluid[c] {
                            plane[o].diag = 0.0;
                            continue;
                        }
                        let tc = t[c];
                        let mut a = Stencil {
                            diag: 1.0 / dt,
                            rhs: tc / dt,
                            ..Stencil::default()
                        };
                        for d in 0..3 {
                            let sd = st[d];
                            let inv = 1.0 / self.h[d];
                            let (am, ap) = (vel[d][c], vel[d][c + sd]);
                            for (slot, nb, inward) in
                                [(2 * d, c - sd, am), (2 * d + 1, c + sd, -ap)]
                            {
                                let mut g = inward.max(0.0) * inv;
                                if fluid[nb] {
                                    let a_t = 0.5 * (nu_t[c] + nu_t[nb]) / PRANDTL_T;
                                    g += (self.alpha + a_t) * inv * inv;
                                } else if solid[nb] && !adiabatic[nb] {
                                    let wall = 2.0 * self.alpha * inv * inv;
                                    a.diag += wall;
                                    a.rhs += wall * t[nb];
                                }
                                if g > 0.0 {
                                    a.nb[slot] = g;
                                    a.diag += g;
                                }
                            }
                            if am != 0.0 {
                                let up = if am >= 0.0 { t[c - sd] } else { tc };
                                a.rhs += am
                                    * inv
                                    * (van_leer_face(
                                        am,
                                        lim(c - 2 * sd),
                                        t[c - sd],
                                        tc,
                                        lim(c + sd),
                                    ) - up);
                            }
                            if ap != 0.0 {
                                let up = if ap >= 0.0 { tc } else { t[c + sd] };
                                a.rhs -= ap
                                    * inv
                                    * (van_leer_face(
                                        ap,
                                        lim(c - sd),
                                        tc,
                                        t[c + sd],
                                        lim(c + 2 * sd),
                                    ) - up);
                            }
                        }
                        plane[o] = a;
                    }
                }
            });
        self.relax(st, &s.stencil[0], &mut s.t, 3);
    }

    /// Marches until the flow is steady or `t_end` is reached. When it does not settle (vortex
    /// shedding, puffing plume) the fields left in `s` are the time average over the last 40 %.
    fn march(
        &self,
        s: &mut NsState,
        t_end: f64,
        u_ref: f64,
        t_ref: f64,
        max_steps: usize,
    ) -> NsMarch {
        // Clean start: potential flow through the obstacles
        self.fill_ghosts(s);
        for d in 0..3 {
            s.star[d].copy_from_slice(&s.vel[d]);
        }
        self.project(s, 1.0, u_ref, 0.0, 1e-3, 60);
        s.p.fill(0.0);

        let mut time = 0.0;
        let mut steps = 0;
        let mut converged = false;
        let mut mean = Snapshot::zero(s.len);
        let mut prev: Option<Snapshot> = None;
        let mut next_check = 0.5 * t_ref;
        while time < t_end && steps < max_steps {
            self.fill_ghosts(s);
            self.update_eddy_viscosity(s);
            let dt = self.time_step(s).min(t_end - time).max(1e-12);
            self.predict(s, dt);
            self.project(s, dt, u_ref, 0.03, 1e-5, 30);
            self.fill_ghosts(s);
            self.advance_temperature(s, dt);
            time += dt;
            steps += 1;
            if time >= 0.6 * t_end {
                mean.add(s, dt);
            }
            if time >= next_check {
                next_check = time + 0.25 * t_ref;
                let mut now = Snapshot::zero(s.len);
                now.add(s, 1.0);
                now.time = time;
                if let Some(old) = &prev {
                    // RMS change per reference time, relative to the reference scales
                    let rate = t_ref / (time - old.time);
                    let (mut dv2, mut dt2, mut t_span, mut cnt) = (0.0, 0.0, 0.1_f64, 0usize);
                    for c in (0..s.len).filter(|&c| s.fluid[c]) {
                        for (new, old) in now.vel.iter().zip(&old.vel) {
                            dv2 += (new[c] - old[c]).powi(2);
                        }
                        dt2 += (now.t[c] - old.t[c]).powi(2);
                        t_span = t_span.max((now.t[c] - self.t_in).abs());
                        cnt += 1;
                    }
                    let scale = rate / (cnt.max(1) as f64).sqrt();
                    if dv2.sqrt() * scale < STEADY_TOL * u_ref
                        && dt2.sqrt() * scale < STEADY_TOL * t_span
                    {
                        converged = true;
                        break;
                    }
                }
                prev = Some(now);
            }
        }
        if !converged && mean.time > 0.0 {
            mean.store(s);
        }
        // Tight closing projection: whatever is reported conserves mass to solver precision.
        let p_keep = s.p.clone();
        for d in 0..3 {
            s.star[d].copy_from_slice(&s.vel[d]);
        }
        self.project(s, 1.0, u_ref, 0.0, 1e-9, 200);
        s.p = p_keep;
        self.fill_ghosts(s);
        NsMarch {
            steps,
            time_s: time,
            converged,
        }
    }

    /// Discrete divergence `[1/s]` of cell `c`.
    fn divergence(&self, s: &NsState, c: usize) -> f64 {
        (0..3)
            .map(|d| (s.vel[d][c + s.st[d]] - s.vel[d][c]) / self.h[d])
            .sum()
    }
}

/// One level of the pressure multigrid: 7-point conductances with one zero ghost layer.
struct MgLevel {
    n: [usize; 3],
    h: [f64; 3],
    st: [usize; 3],
    /// Conductance to the lower neighbour along each axis.
    g: [Vec<f64>; 3],
    /// Conductance to open (`p` prescribed) faces along each axis.
    gb: [Vec<f64>; 3],
    inv_diag: Vec<f64>,
    diag: Vec<f64>,
    x: Vec<f64>,
    b: Vec<f64>,
    /// Per-axis coarsening factor from this level to the next.
    ratio: [usize; 3],
}

impl MgLevel {
    fn new(n: [usize; 3], h: [f64; 3]) -> Self {
        let st = [1, n[0] + 2, (n[0] + 2) * (n[1] + 2)];
        let len = st[2] * (n[2] + 2);
        let z = vec![0.0; len];
        Self {
            n,
            h,
            st,
            g: [z.clone(), z.clone(), z.clone()],
            gb: [z.clone(), z.clone(), z.clone()],
            inv_diag: z.clone(),
            diag: z.clone(),
            x: z.clone(),
            b: z,
            ratio: [1; 3],
        }
    }

    #[inline(always)]
    fn idx(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (ix + 1) + self.st[1] * (iy + 1) + self.st[2] * (iz + 1)
    }

    fn build_diag(&mut self) {
        for iz in 0..self.n[2] {
            for iy in 0..self.n[1] {
                for ix in 0..self.n[0] {
                    let c = self.idx(ix, iy, iz);
                    let d: f64 = (0..3)
                        .map(|a| self.gb[a][c] + self.g[a][c] + self.g[a][c + self.st[a]])
                        .sum();
                    self.diag[c] = d;
                    self.inv_diag[c] = if d > 0.0 { 1.0 / d } else { 0.0 };
                }
            }
        }
    }

    /// Calls `f(row_start, iy + iz)` for every row of interior cells.
    fn for_rows(&self, mut f: impl FnMut(usize, usize)) {
        for iz in 0..self.n[2] {
            for iy in 0..self.n[1] {
                f(self.idx(0, iy, iz), iy + iz);
            }
        }
    }

    /// Conductances of one row: lower and upper neighbour along Y and Z, and X including the end face.
    #[inline(always)]
    fn row_conductances(&self, row: usize) -> [&[f64]; 5] {
        let [_, sy, sz] = self.st;
        let n = self.n[0];
        [
            &self.g[0][row..row + n + 1],
            &self.g[1][row..row + n],
            &self.g[1][row + sy..row + sy + n],
            &self.g[2][row..row + n],
            &self.g[2][row + sz..row + sz + n],
        ]
    }

    /// One Gauss-Seidel half sweep over the cells of `color`.
    fn relax(&self, x: &mut [f64], b: &[f64], color: usize) {
        let [_, sy, sz] = self.st;
        let n = self.n[0];
        self.for_rows(|row, parity| {
            let [gx, gy0, gy1, gz0, gz1] = self.row_conductances(row);
            let (b, inv) = (&b[row..row + n], &self.inv_diag[row..row + n]);
            // `cur` holds the row with one ghost on either side
            let (lo, rest) = x.split_at_mut(row - 1);
            let (cur, hi) = rest.split_at_mut(n + 2);
            let (ym, zm) = (&lo[row - sy..][..n], &lo[row - sz..][..n]);
            let (yp, zp) = (&hi[sy - n - 1..][..n], &hi[sz - n - 1..][..n]);
            for i in ((color + parity) & 1..n).step_by(2) {
                cur[i + 1] = (b[i]
                    + gx[i] * cur[i]
                    + gx[i + 1] * cur[i + 2]
                    + gy0[i] * ym[i]
                    + gy1[i] * yp[i]
                    + gz0[i] * zm[i]
                    + gz1[i] * zp[i])
                    * inv[i];
            }
        });
    }

    /// `A x` for the cells of one row.
    #[inline(always)]
    fn apply_row(&self, x: &[f64], row: usize, out: &mut [f64]) {
        let [_, sy, sz] = self.st;
        let n = self.n[0];
        let [gx, gy0, gy1, gz0, gz1] = self.row_conductances(row);
        let (d, cur) = (&self.diag[row..row + n], &x[row - 1..row + n + 1]);
        let (ym, yp) = (&x[row - sy..][..n], &x[row + sy..][..n]);
        let (zm, zp) = (&x[row - sz..][..n], &x[row + sz..][..n]);
        for (i, o) in out[..n].iter_mut().enumerate() {
            *o = d[i] * cur[i + 1]
                - gx[i] * cur[i]
                - gx[i + 1] * cur[i + 2]
                - gy0[i] * ym[i]
                - gy1[i] * yp[i]
                - gz0[i] * zm[i]
                - gz1[i] * zp[i];
        }
    }

    fn apply(&self, x: &[f64], y: &mut [f64]) {
        self.for_rows(|row, _| self.apply_row(x, row, &mut y[row..row + self.n[0]]));
    }
}

/// Conjugate gradients preconditioned with a symmetric red-black multigrid V-cycle for the fluid-only
/// pressure equation. Mesh-independent, unlike incomplete factorisations.
struct PressureMg {
    levels: Vec<MgLevel>,
    /// `(ghosted cell, unknown)` index pairs of all fluid cells.
    map: Vec<(usize, usize)>,
    rhs: Vec<f64>,
    x: Vec<f64>,
}

impl PressureMg {
    fn level0(n: [usize; 3], h: [f64; 3]) -> Self {
        Self {
            levels: vec![MgLevel::new(n, h)],
            map: Vec::new(),
            rhs: Vec::new(),
            x: Vec::new(),
        }
    }

    /// Connects interior cell `ijk` with its lower neighbour along `d`.
    fn link(&mut self, d: usize, ijk: [usize; 3]) {
        let l = &mut self.levels[0];
        let c = l.idx(ijk[0], ijk[1], ijk[2]);
        l.g[d][c] = l.h[0] * l.h[1] * l.h[2] / (l.h[d] * l.h[d]);
    }

    /// Dirichlet face half a cell away along `d`.
    fn open(&mut self, d: usize, ijk: [usize; 3]) {
        let l = &mut self.levels[0];
        let c = l.idx(ijk[0], ijk[1], ijk[2]);
        l.gb[d][c] += 2.0 * l.h[0] * l.h[1] * l.h[2] / (l.h[d] * l.h[d]);
    }

    fn finish(mut self) -> Self {
        self.levels[0].build_diag();
        loop {
            let f = self.levels.last_mut().unwrap();
            // Semi-coarsening: only the strongly coupled (finest) directions
            let h_min = (0..3)
                .filter(|&d| f.n[d] > 2)
                .map(|d| f.h[d])
                .fold(f64::INFINITY, f64::min);
            let ratio = [0, 1, 2].map(|d| {
                if f.n[d] > 2 && f.h[d] <= 1.5 * h_min {
                    2
                } else {
                    1
                }
            });
            if ratio == [1; 3] {
                break;
            }
            f.ratio = ratio;
            let n = [0, 1, 2].map(|d| f.n[d].div_ceil(ratio[d]));
            let h = [0, 1, 2].map(|d| f.h[d] * ratio[d] as f64);
            let mut l = MgLevel::new(n, h);
            for iz in 0..f.n[2] {
                for iy in 0..f.n[1] {
                    for ix in 0..f.n[0] {
                        let ijk = [ix, iy, iz];
                        let c = f.idx(ix, iy, iz);
                        let cc = l.idx(ix / ratio[0], iy / ratio[1], iz / ratio[2]);
                        for d in 0..3 {
                            l.gb[d][cc] += f.gb[d][c] / ratio[d] as f64;
                            if ijk[d] % ratio[d] == 0 {
                                // face conductance = area / distance, distance grows by `ratio`
                                l.g[d][cc] += f.g[d][c] / ratio[d] as f64;
                            }
                        }
                    }
                }
            }
            l.build_diag();
            self.levels.push(l);
        }
        let len = self.levels[0].x.len();
        self.rhs = vec![0.0; len];
        self.x = vec![0.0; len];
        self
    }

    fn v_cycle(levels: &mut [MgLevel], b: &[f64], x: &mut [f64]) {
        let (l, coarser) = levels.split_first_mut().unwrap();
        x.fill(0.0);
        if coarser.is_empty() {
            for _ in 0..12 {
                l.relax(x, b, 0);
                l.relax(x, b, 1);
            }
            for _ in 0..12 {
                l.relax(x, b, 1);
                l.relax(x, b, 0);
            }
            return;
        }
        l.relax(x, b, 0);
        l.relax(x, b, 1);
        let mut cb = std::mem::take(&mut coarser[0].b);
        let mut cx = std::mem::take(&mut coarser[0].x);
        cb.fill(0.0);
        let r = l.ratio;
        let mut ax = vec![0.0; l.n[0]];
        for iz in 0..l.n[2] {
            for iy in 0..l.n[1] {
                let row = l.idx(0, iy, iz);
                let crow = coarser[0].idx(0, iy / r[1], iz / r[2]);
                l.apply_row(x, row, &mut ax);
                for (ix, a) in ax.iter().enumerate() {
                    cb[crow + ix / r[0]] += b[row + ix] - a;
                }
            }
        }
        Self::v_cycle(coarser, &cb, &mut cx);
        for iz in 0..l.n[2] {
            for iy in 0..l.n[1] {
                let row = l.idx(0, iy, iz);
                let crow = coarser[0].idx(0, iy / r[1], iz / r[2]);
                for ix in 0..l.n[0] {
                    let c = row + ix;
                    if l.diag[c] > 0.0 {
                        x[c] += cx[crow + ix / r[0]];
                    }
                }
            }
        }
        coarser[0].b = cb;
        coarser[0].x = cx;
        l.relax(x, b, 1);
        l.relax(x, b, 0);
    }

    /// Solves `A x = b` until the RMS residual drops below `abs_tol` or `rel_tol` times its start value.
    fn solve(&mut self, b: &[f64], x: &mut [f64], rel_tol: f64, abs_tol: f64, max_iter: usize) {
        let n = b.len();
        let cells = self.levels[0].n.iter().product::<usize>().max(1) as f64;
        let dot = |a: &[f64], c: &[f64]| a.iter().zip(c).map(|(u, v)| u * v).sum::<f64>();
        let mut r = vec![0.0; n];
        let mut z = vec![0.0; n];
        let mut ap = vec![0.0; n];
        self.levels[0].apply(x, &mut ap);
        for c in 0..n {
            r[c] = b[c] - ap[c];
        }
        let r0 = (dot(&r, &r) / cells).sqrt();
        let target = abs_tol.max(rel_tol * r0);
        if r0 <= abs_tol {
            return;
        }
        Self::v_cycle(&mut self.levels, &r, &mut z);
        let mut p = z.clone();
        let mut rz = dot(&r, &z);
        for _ in 0..max_iter {
            self.levels[0].apply(&p, &mut ap);
            let pap = dot(&p, &ap);
            if pap.is_nan() || pap <= 0.0 {
                return;
            }
            let a = rz / pap;
            for c in 0..n {
                x[c] += a * p[c];
                r[c] -= a * ap[c];
            }
            if (dot(&r, &r) / cells).sqrt() <= target {
                return;
            }
            Self::v_cycle(&mut self.levels, &r, &mut z);
            let rz_new = dot(&r, &z);
            let beta = rz_new / rz;
            rz = rz_new;
            for c in 0..n {
                p[c] = z[c] + beta * p[c];
            }
        }
    }
}

fn trace_3d_cfd_streamlines(
    dims: [usize; 3],
    grid_min: [f32; 3],
    cell_size: [f32; 3],
    is_solid: &[bool],
    vel: &[[f32; 3]],
    temp_k: &[f32],
    cfg: &Cfd3DConfig,
) -> Vec<CfdStreamline> {
    let [nx, ny, nz] = dims;
    let [dx, dy, dz] = cell_size;
    let idx = |ix: usize, iy: usize, iz: usize| ix + iy * nx + iz * nx * ny;

    let sample = |p: [f32; 3]| -> Option<([f32; 3], f32)> {
        let fx = (p[0] - grid_min[0]) / dx - 0.5;
        let fy = (p[1] - grid_min[1]) / dy - 0.5;
        let fz = (p[2] - grid_min[2]) / dz - 0.5;
        if fx < 0.0
            || fy < 0.0
            || fz < 0.0
            || fx > (nx - 1) as f32
            || fy > (ny - 1) as f32
            || fz > (nz - 1) as f32
        {
            return None;
        }
        let x0 = (fx.floor() as usize).min(nx - 2);
        let y0 = (fy.floor() as usize).min(ny - 2);
        let z0 = (fz.floor() as usize).min(nz - 2);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let tz = fz - z0 as f32;
        let mut v_acc = [0.0_f32; 3];
        let mut t_acc = 0.0_f32;
        let mut w_sum = 0.0_f32;
        for (xi, wx) in [(x0, 1.0 - tx), (x0 + 1, tx)] {
            for (yi, wy) in [(y0, 1.0 - ty), (y0 + 1, ty)] {
                for (zi, wz) in [(z0, 1.0 - tz), (z0 + 1, tz)] {
                    let g = idx(xi, yi, zi);
                    if !is_solid[g] {
                        let w = wx * wy * wz;
                        v_acc[0] += vel[g][0] * w;
                        v_acc[1] += vel[g][1] * w;
                        v_acc[2] += vel[g][2] * w;
                        t_acc += temp_k[g] * w;
                        w_sum += w;
                    }
                }
            }
        }
        if w_sum < 0.35 {
            return None;
        }
        Some((
            [v_acc[0] / w_sum, v_acc[1] / w_sum, v_acc[2] / w_sum],
            t_acc / w_sum,
        ))
    };

    // 7 x 6 seeds spread over the inlet plane (forced) or a horizontal plane around the lower part of
    // the warm assembly (natural convection)
    let spread = |i: usize, count: usize, n: usize| 1 + i * n.saturating_sub(3) / (count - 1);
    let stream = usize::from(cfg.axis.is_y_axis());
    let n_stream = dims[stream];
    let mut seeds = Vec::new();
    for b in 0..6 {
        for a in 0..7 {
            let cell = if cfg.inlet_velocity_m_s < 0.05 {
                [spread(a, 7, nx), spread(b, 6, ny), (nz / 3).max(1)]
            } else {
                let mut c = [0, 0, spread(b, 6, nz)];
                c[stream] = if cfg.axis.is_reversed() {
                    n_stream - 2
                } else {
                    1
                };
                c[1 - stream] = spread(a, 7, dims[1 - stream]);
                c
            };
            if !is_solid[idx(cell[0], cell[1], cell[2])] {
                seeds.push([0, 1, 2].map(|d| grid_min[d] + (cell[d] as f32 + 0.5) * cell_size[d]));
            }
        }
    }

    let ds = dx.min(dy).min(dz) * 0.6;
    // Long enough for any path through the domain, including a few turns in a recirculation
    let max_steps = (3.0 * (nx as f32 * dx + ny as f32 * dy + nz as f32 * dz) / ds) as usize;
    let mut lines = Vec::new();
    for seed in seeds {
        let mut pts = Vec::new();
        let mut p = seed;
        for _ in 0..max_steps {
            let Some((v1, t1)) = sample(p) else { break };
            let sp1 = (v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]).sqrt();
            if sp1 < 1e-3 {
                break;
            }
            pts.push(CfdStreamPoint {
                pos: p,
                speed_m_s: sp1,
                t_fluid_k: t1,
                arc_norm: 0.0,
            });
            let mid = [
                p[0] + (v1[0] / sp1) * 0.5 * ds,
                p[1] + (v1[1] / sp1) * 0.5 * ds,
                p[2] + (v1[2] / sp1) * 0.5 * ds,
            ];
            let Some((v2, _)) = sample(mid) else { break };
            let sp2 = (v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]).sqrt();
            if sp2 < 1e-3 {
                break;
            }
            p = [
                p[0] + (v2[0] / sp2) * ds,
                p[1] + (v2[1] / sp2) * ds,
                p[2] + (v2[2] / sp2) * ds,
            ];
        }
        // Keep the drawn polyline light: at most about 80 points, always including the last one
        let keep = pts.len().div_ceil(80).max(1);
        let last = pts.len().saturating_sub(1);
        let mut i = 0;
        pts.retain(|_| {
            i += 1;
            (i - 1) % keep == 0 || i - 1 == last
        });
        if pts.len() >= 5 {
            let mut acc = 0.0_f32;
            let mut lens = vec![0.0_f32; pts.len()];
            for i in 1..pts.len() {
                let d0 = pts[i].pos[0] - pts[i - 1].pos[0];
                let d1 = pts[i].pos[1] - pts[i - 1].pos[1];
                let d2 = pts[i].pos[2] - pts[i - 1].pos[2];
                acc += (d0 * d0 + d1 * d1 + d2 * d2).sqrt();
                lens[i] = acc;
            }
            if acc > ds * 3.0 {
                for i in 0..pts.len() {
                    pts[i].arc_norm = lens[i] / acc;
                }
                lines.push(CfdStreamline { points: pts });
            }
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh3d::{ThermalPreset3D, ThermalScene3D};
    use crate::solver3d::solve_thermal_3d;

    #[test]
    fn natural_convection_buoyancy_creates_upward_plume() {
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        // At 16 cells the thermal grid misses the 65 W die altogether (zero heat input, everything at
        // ambient), so there is nothing to drive a plume; 22 cells resolve it.
        scene.grid_resolution = 22;
        let sol = solve_thermal_3d(&scene).unwrap();
        assert!(sol.total_heat_in_w > 60.0, "the die must be resolved");
        let cfg = Cfd3DConfig {
            inlet_velocity_m_s: 0.0, // Pure natural convection!
            enable_buoyancy: true,
            n_steps: 18,
            ..Default::default()
        };
        let cfd = solve_cfd_3d_navier_stokes(&sol, &cfg).unwrap();
        assert!(
            cfd.max_buoyancy_w_m_s > 0.01,
            "buoyancy must generate upward +Z plume"
        );
        assert!(
            !cfd.streamlines.is_empty(),
            "natural convection should trace buoyant streamlines"
        );
    }

    #[test]
    fn forced_3d_ns_generates_pressure_drop_and_streamlines() {
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        scene.grid_resolution = 16;
        let sol = solve_thermal_3d(&scene).unwrap();
        let cfg = Cfd3DConfig {
            inlet_velocity_m_s: 2.5,
            enable_buoyancy: true,
            n_steps: 16,
            ..Default::default()
        };
        let cfd = solve_cfd_3d_navier_stokes(&sol, &cfg).unwrap();
        assert!(cfd.max_speed_m_s > 1.0);
        assert!(cfd.pressure_drop_pa > 0.0);
        assert!(!cfd.streamlines.is_empty());
    }

    // ----- Conservation laws and symmetry, through the public entry point -----

    /// Heatsink scene on the coarsest comfortable grid that resolves the die.
    fn heatsink_solution() -> ThermalSolution3D {
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        scene.grid_resolution = 22;
        solve_thermal_3d(&scene).unwrap()
    }

    fn run(sol: &ThermalSolution3D, axis: CfdFlowAxis, u: f64) -> Cfd3DSolution {
        let cfg = Cfd3DConfig {
            axis,
            inlet_velocity_m_s: u,
            ..Default::default()
        };
        solve_cfd_3d_navier_stokes(sol, &cfg).unwrap()
    }

    #[test]
    fn forced_flow_is_divergence_free_and_conserves_mass() {
        let sol = heatsink_solution();
        for axis in [CfdFlowAxis::PosX, CfdFlowAxis::NegY] {
            let u = 2.0;
            let c = run(&sol, axis, u);
            let h = c.cell_size.iter().copied().fold(f32::INFINITY, f32::min) as f64;
            assert!(
                c.max_divergence * h / u < 1e-4,
                "{axis:?}: div u * h / u_in = {}",
                c.max_divergence * h / u
            );
            let rel = (c.mass_flow_in_kg_s - c.mass_flow_out_kg_s).abs() / c.mass_flow_in_kg_s;
            assert!(rel < 1e-5, "{axis:?}: mass imbalance {rel}");

            // Control volume from the inlet to any cross-section: what enters leaves through the
            // section or the open top. Uses only the reported cell-centre velocities.
            let (d, sign) = match axis {
                CfdFlowAxis::PosX => (0, 1.0),
                _ => (1, -1.0),
            };
            let n = c.dims;
            let plane = |pos: usize| {
                let mut q = 0.0_f64;
                for k in 0..n[2] {
                    for a in 0..n[1 - d] {
                        let (i, j) = if d == 0 { (pos, a) } else { (a, pos) };
                        q += sign * c.velocity_m_s[i + n[0] * (j + n[1] * k)][d] as f64;
                    }
                }
                q * (c.cell_size[1 - d] * c.cell_size[2]) as f64
            };
            let top = |pos: usize| {
                (0..n[1 - d])
                    .map(|a| {
                        let (i, j) = if d == 0 { (pos, a) } else { (a, pos) };
                        c.velocity_m_s[i + n[0] * (j + n[1] * (n[2] - 1))][2] as f64
                    })
                    .sum::<f64>()
                    * (c.cell_size[0] * c.cell_size[1]) as f64
            };
            let q_in = u * ((n[1 - d] * n[2]) as f32 * c.cell_size[1 - d] * c.cell_size[2]) as f64;
            let mut lost = 0.0;
            for step in 0..n[d] {
                let pos = if sign > 0.0 { step } else { n[d] - 1 - step };
                lost += top(pos);
                let through = plane(pos) + lost;
                assert!(
                    (through / q_in - 1.0).abs() < 0.05,
                    "{axis:?} section {pos}: {through:.3e} of {q_in:.3e} m3/s"
                );
            }
        }
    }

    #[test]
    fn pressure_drop_and_seeds_follow_the_flow_axis() {
        // The heatsink is symmetric about both vertical mid-planes: reversing the flow must not change
        // the pressure drop, and a few Pa is all that 2.4 Pa of dynamic pressure can produce.
        let sol = heatsink_solution();
        for (fwd, rev) in [
            (CfdFlowAxis::PosX, CfdFlowAxis::NegX),
            (CfdFlowAxis::PosY, CfdFlowAxis::NegY),
        ] {
            let (a, b) = (run(&sol, fwd, 2.0), run(&sol, rev, 2.0));
            assert!(a.pressure_drop_pa > 0.0);
            assert!(
                (a.pressure_drop_pa / b.pressure_drop_pa - 1.0).abs() < 0.05,
                "{fwd:?} {} Pa vs {rev:?} {} Pa",
                a.pressure_drop_pa,
                b.pressure_drop_pa
            );
            let q = 0.5 * 1.18 * 2.0 * 2.0;
            assert!(a.pressure_drop_pa < 10.0 * q, "{} Pa", a.pressure_drop_pa);
            let d = usize::from(fwd.is_y_axis());
            for (c, upstream) in [(&a, true), (&b, false)] {
                let mid = 0.5 * (c.grid_min[d] + c.grid_max[d]);
                assert!(c.streamlines.len() > 20);
                for l in &c.streamlines {
                    assert_eq!(l.points[0].pos[d] < mid, upstream, "seed on the inlet side");
                }
            }
        }
    }

    #[test]
    fn coarser_grid_gives_a_comparable_pressure_drop() {
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::MotorDriverEnclosure);
        let dp = [20, 32].map(|r| {
            scene.grid_resolution = r;
            run(&solve_thermal_3d(&scene).unwrap(), CfdFlowAxis::PosX, 2.0).pressure_drop_pa
        });
        assert!((dp[0] / dp[1] - 1.0).abs() < 0.25, "{dp:?} Pa");
    }

    #[test]
    fn natural_plume_rises_symmetrically_and_cold_body_sinks() {
        let mut sol = heatsink_solution();
        let c = run(&sol, CfdFlowAxis::PosX, 0.0);
        let [nx, ny, nz] = c.dims;
        // Buoyant velocity scale sqrt(g beta dT H) bounds the plume
        let dt = sol.t_max_k - 298.15;
        let height = (c.grid_max[2] - c.grid_min[2]) as f64;
        let u_b = (9.81 / 298.15 * dt * height).sqrt();
        assert!(
            c.max_buoyancy_w_m_s > 0.1 * u_b && c.max_buoyancy_w_m_s < u_b,
            "w = {} m/s, buoyant scale {u_b}",
            c.max_buoyancy_w_m_s
        );
        let w_half = |upper: bool| {
            let mut q = 0.0_f64;
            for j in 0..ny {
                for i in 0..nx {
                    if (2 * i + 1 > nx) == upper && 2 * i + 1 != nx {
                        q += c.velocity_m_s[i + nx * (j + ny * (nz - 3))][2] as f64;
                    }
                }
            }
            q
        };
        let (l, r) = (w_half(false), w_half(true));
        assert!(
            l > 0.0 && r > 0.0 && (l / r - 1.0).abs() < 0.05,
            "{l} vs {r}"
        );

        // Mirrored about ambient, the same body must drive the fluid down
        for t in sol.grid_temps_k.iter_mut().filter(|t| t.is_finite()) {
            *t = 2.0 * 298.15 - *t;
        }
        let cold = run(&sol, CfdFlowAxis::PosX, 0.0);
        let w_min = cold.velocity_m_s.iter().map(|v| v[2]).fold(0.0, f32::min) as f64;
        assert!(w_min < -0.1 * u_b, "cold body: w_min = {w_min}");
        assert!(-w_min > 2.0 * cold.max_buoyancy_w_m_s);
    }

    #[test]
    fn outlet_temperature_is_that_of_leaving_fluid_and_horizon_scales_with_steps() {
        let sol = heatsink_solution();
        let c = run(&sol, CfdFlowAxis::PosY, 2.0);
        assert!(c.t_outlet_max_c > 25.0 && c.t_outlet_mean_c > 25.0);
        assert!(c.t_outlet_mean_c <= c.t_outlet_max_c);
        // No open face touches the heatsink, so air leaves cooler than the wall
        assert!(c.t_outlet_max_c < sol.t_max_k - 273.15 - 5.0);
        // 28 steps = 4 flow-through times unless the flow settled earlier
        assert!(c.converged || (c.flow_through_times - 4.0).abs() < 1e-6);
        let u = 2.0;
        let l = (c.grid_max[1] - c.grid_min[1]) as f64;
        assert!((c.simulated_time_s * u / l / c.flow_through_times - 1.0).abs() < 1e-3);
    }

    #[test]
    fn degenerate_inputs_are_rejected_or_stay_finite() {
        let sol = heatsink_solution();
        for (u, nu) in [(0.0, 1.65e-5), (1e-9, 0.0), (-3.0, 1.65e-5), (150.0, 0.0)] {
            let cfg = Cfd3DConfig {
                inlet_velocity_m_s: u,
                nu_m2_s: nu,
                n_steps: 0,
                ..Default::default()
            };
            let c = solve_cfd_3d_navier_stokes(&sol, &cfg).unwrap();
            assert!(c.max_speed_m_s.is_finite() && c.pressure_drop_pa.is_finite());
            assert!(c.temp_k.iter().all(|t| t.is_finite()));
        }
        for bad in [f64::NAN, f64::INFINITY] {
            let cfg = Cfd3DConfig {
                inlet_velocity_m_s: bad,
                ..Default::default()
            };
            assert!(solve_cfd_3d_navier_stokes(&sol, &cfg).is_err());
        }
        let mut empty = sol;
        empty.grid_temps_k.clear();
        assert!(solve_cfd_3d_navier_stokes(&empty, &Cfd3DConfig::default()).is_err());
    }

    // ----- Benchmarks of the Navier-Stokes core -----

    /// Plane channel along X with no-slip walls at both Z ends, slip sides, uniform inlet.
    fn plane_channel(nx: usize, nz: usize, dx: f64, gap: f64, u: f64, nu: f64) -> NsProblem {
        let n = [nx, 4, nz + 2];
        let mut solid = vec![false; n[0] * n[1] * n[2]];
        for iy in 0..n[1] {
            for ix in 0..nx {
                solid[ix + nx * iy] = true;
                solid[ix + nx * (iy + n[1] * (nz + 1))] = true;
            }
        }
        NsProblem {
            n,
            h: [dx, gap / nz as f64, gap / nz as f64],
            wall_t: vec![f64::NAN; solid.len()],
            solid,
            side: [
                NsSide::Inlet(u),
                NsSide::Open,
                NsSide::Slip,
                NsSide::Slip,
                NsSide::Slip,
                NsSide::Slip,
            ],
            nu,
            alpha: nu / 0.71,
            g_beta: 0.0,
            t_in: 300.0,
        }
    }

    #[test]
    fn developed_channel_flow_matches_poiseuille_profile_and_pressure_gradient() {
        // u(z) = 6 U z/H (1 - z/H), -dp/dx = 12 mu U / H^2; Re_Dh = 100, L = 6 H
        let (gap, u, nz) = (0.004, 0.2, 12);
        let nu = u * 2.0 * gap / 100.0;
        let ns = plane_channel(48, nz, gap / 8.0, gap, u, nu);
        let mut st = ns.init();
        let l = 48.0 * ns.h[0];
        let run = ns.march(&mut st, 12.0 * l / u, u, l / u, 20_000);
        assert!(run.converged, "steady after {} steps", run.steps);
        for iz in 0..nz {
            let z = (iz as f64 + 0.5) / nz as f64;
            let exact = 6.0 * u * z * (1.0 - z);
            let c = ns.gi(&st, 40, 1, iz + 1);
            assert!(
                (st.vel[0][c] - exact).abs() < 0.02 * u,
                "z/H={z:.3}: u={} exact {exact}",
                st.vel[0][c]
            );
        }
        let p = |ix: usize| st.p[ns.gi(&st, ix, 1, nz / 2)];
        let grad = (p(32) - p(44)) / (12.0 * ns.h[0]);
        let exact = 12.0 * nu * u / (gap * gap);
        assert!(
            (grad / exact - 1.0).abs() < 0.03,
            "dp/dx={grad}, Poiseuille {exact} m/s2"
        );
    }

    #[test]
    fn heated_channel_matches_analytic_nusselt_and_energy_balance() {
        // Isothermal parallel plates, fully developed: Nu_Dh = 7.541 (Shah & London)
        let (gap, u, nz) = (0.004, 0.1, 12);
        let nu = u * 2.0 * gap / 50.0;
        let mut ns = plane_channel(60, nz, gap / 6.0, gap, u, nu);
        for (w, s) in ns.wall_t.iter_mut().zip(&ns.solid) {
            if *s {
                *w = 310.0;
            }
        }
        let mut st = ns.init();
        let l = 60.0 * ns.h[0];
        let run = ns.march(&mut st, 20.0 * l / u, u, l / u, 20_000);
        assert!(run.converged, "steady after {} steps", run.steps);
        let bulk = |ix: usize| {
            (0..nz)
                .map(|k| st.vel[0][ns.gi(&st, ix, 1, k + 1)] * st.t[ns.gi(&st, ix, 1, k + 1)])
                .sum::<f64>()
                / (u * nz as f64)
        };
        let wall_flux = |ix: usize| {
            [1, nz]
                .map(|k| ns.alpha * 2.0 * (310.0 - st.t[ns.gi(&st, ix, 1, k)]) / ns.h[2])
                .iter()
                .sum::<f64>()
        };
        let ix = 40;
        let nusselt = 0.5 * wall_flux(ix) * 2.0 * gap / (ns.alpha * (310.0 - bulk(ix)));
        assert!((nusselt / 7.541 - 1.0).abs() < 0.03, "Nu = {nusselt}");
        // m cp (T_out - T_in) = wall heat over the whole channel (per unit depth and rho cp); the
        // outflow face carries the upwind cell value, the inlet adds a little axial conduction.
        let gained = u * gap * (bulk(59) - ns.t_in);
        let given: f64 = (0..60).map(|i| wall_flux(i) * ns.h[0]).sum();
        assert!((gained / given - 1.0).abs() < 0.02, "{gained} vs {given}");
    }

    #[test]
    fn differentially_heated_cavity_matches_de_vahl_davis_benchmark() {
        // de Vahl Davis (1983), air Pr = 0.71, Ra = 1e4: Nu = 2.243, u_max = 16.178, w_max = 19.617
        // (velocities in alpha/L). Hot wall at -X, cold at +X, gravity along -Z.
        let m = 24usize;
        let n = [m + 2, 3, m + 2];
        let l = 0.02;
        let h = l / m as f64;
        let len = n[0] * n[1] * n[2];
        let (mut solid, mut wall_t) = (vec![false; len], vec![f64::NAN; len]);
        for iz in 0..n[2] {
            for iy in 0..n[1] {
                for ix in 0..n[0] {
                    let g = ix + n[0] * (iy + n[1] * iz);
                    let rim_z = iz == 0 || iz == n[2] - 1;
                    solid[g] = rim_z || ix == 0 || ix == n[0] - 1;
                    if !rim_z && ix == 0 {
                        wall_t[g] = 305.0;
                    } else if !rim_z && ix == n[0] - 1 {
                        wall_t[g] = 295.0;
                    }
                }
            }
        }
        let (pr, ra) = (0.71, 1.0e4);
        let nu = 1.6e-5;
        let alpha = nu / pr;
        let g_beta = ra * nu * alpha / (10.0 * l * l * l);
        let ns = NsProblem {
            n,
            h: [h; 3],
            solid,
            wall_t,
            side: [NsSide::Slip; 6],
            nu,
            alpha,
            g_beta,
            t_in: 300.0,
        };
        let mut st = ns.init();
        let u_ref = (g_beta * 10.0 * l).sqrt();
        let t_ref = l / u_ref;
        let run = ns.march(&mut st, 120.0 * t_ref, u_ref, t_ref, 40_000);
        assert!(run.converged, "steady after {} steps", run.steps);
        let scale = l / alpha;
        let mut nu_hot = 0.0;
        let (mut u_max, mut w_max) = (0.0_f64, 0.0_f64);
        for k in 1..=m {
            nu_hot += 2.0 * (305.0 - st.t[ns.gi(&st, 1, 1, k)]) / 10.0;
            // mid-plane velocities sit exactly on the faces at m/2
            u_max = u_max.max(st.vel[0][ns.gi(&st, 1 + m / 2, 1, k)] * scale);
            w_max = w_max.max(st.vel[2][ns.gi(&st, k, 1, 1 + m / 2)] * scale);
        }
        assert!((nu_hot / 2.243 - 1.0).abs() < 0.03, "Nu={nu_hot}");
        assert!((u_max / 16.178 - 1.0).abs() < 0.03, "u_max={u_max}");
        assert!((w_max / 19.617 - 1.0).abs() < 0.03, "w_max={w_max}");
    }
}
