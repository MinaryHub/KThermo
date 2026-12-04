//! True 3D Incompressible Navier-Stokes CFD Solver with Boussinesq Thermal Buoyancy:
//! - Solves 3D momentum `(u, v, w)` with upwind advection + viscous + mixing-length eddy diffusion
//! - Solves Boussinesq buoyancy force `f_z = g * beta * (T - T_ref)` for genuine natural convection plumes
//! - Enforces divergence-free continuity (`div u = 0`) via 3D Pressure Poisson Equation (SSOR-PCG)
//! - Solves 3D fluid advection-diffusion energy equation coupled to heated solid walls
//! - Produces real 3D RK2 streamlines (`CfdStreamline`) showing eddies, fin bypass & rising plumes!

use serde::{Deserialize, Serialize};

use crate::cfd_channel::{CfdFlowAxis, CfdStreamPoint, CfdStreamline};
use crate::solver3d::ThermalSolution3D;
use crate::solver_accel::{solve_spd_pcg, CsrMatrixRef, LinearPreconditioner};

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
    /// Number of fractional-step Navier-Stokes time-marching iterations.
    pub n_steps: usize,
}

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
    pub t_outlet_max_c: f64,
    pub streamlines: Vec<CfdStreamline>,
}

/// Solves 3D incompressible Navier-Stokes with Boussinesq buoyancy over a padded fluid enclosure
/// surrounding the solved 3D thermal assembly.
pub fn solve_cfd_3d_navier_stokes(
    sol: &ThermalSolution3D,
    cfg: &Cfd3DConfig,
) -> Result<Cfd3DSolution, String> {
    // Coarsen / pad fluid domain so 3D NS + Pressure Poisson stays interactive (~18..28 per axis)
    let pad_x = 3usize;
    let pad_y = 3usize;
    let pad_z_top = 5usize; // Extra headroom above heatsink/blade for buoyant thermal plume!
    let pad_z_bot = 1usize;

    let [snx, sny, snz] = sol.dims;
    let stride_x = (snx / 18).max(1);
    let stride_y = (sny / 18).max(1);
    let stride_z = (snz / 14).max(1);
    let bnx = snx.div_ceil(stride_x).max(4);
    let bny = sny.div_ceil(stride_y).max(4);
    let bnz = snz.div_ceil(stride_z).max(4);

    let nx = bnx + 2 * pad_x;
    let ny = bny + 2 * pad_y;
    let nz = bnz + pad_z_bot + pad_z_top;
    let n_tot = nx * ny * nz;

    let dx = (sol.grid_max[0] - sol.grid_min[0]).max(1e-4) / bnx as f32;
    let dy = (sol.grid_max[1] - sol.grid_min[1]).max(1e-4) / bny as f32;
    let dz = (sol.grid_max[2] - sol.grid_min[2]).max(1e-4) / bnz as f32;
    let grid_min = [
        sol.grid_min[0] - pad_x as f32 * dx,
        sol.grid_min[1] - pad_y as f32 * dy,
        sol.grid_min[2] - pad_z_bot as f32 * dz,
    ];
    let grid_max = [
        grid_min[0] + nx as f32 * dx,
        grid_min[1] + ny as f32 * dy,
        grid_min[2] + nz as f32 * dz,
    ];

    let idx = |ix: usize, iy: usize, iz: usize| ix + iy * nx + iz * nx * ny;
    let mut is_solid = vec![false; n_tot];
    let mut t_fluid = vec![cfg.t_inlet_k; n_tot];

    // Map solved solid obstacles & wall temperatures onto the 3D CFD grid
    for iz in 0..bnz {
        for iy in 0..bny {
            for ix in 0..bnx {
                let six = (ix * stride_x).min(snx - 1);
                let siy = (iy * stride_y).min(sny - 1);
                let siz = (iz * stride_z).min(snz - 1);
                let sg = six + siy * snx + siz * snx * sny;
                let tk = sol.grid_temps_k.get(sg).copied().unwrap_or(f32::NAN);
                let g = idx(ix + pad_x, iy + pad_y, iz + pad_z_bot);
                if tk.is_finite() {
                    is_solid[g] = true;
                    t_fluid[g] = tk as f64;
                }
            }
        }
    }

    // Build fluid-only Pressure Poisson CSR matrix (-div grad p) once (pure SPD!)
    let mut grid_to_fluid = vec![usize::MAX; n_tot];
    let mut fluid_to_grid = Vec::with_capacity(n_tot);
    for g in 0..n_tot {
        if !is_solid[g] {
            grid_to_fluid[g] = fluid_to_grid.len();
            fluid_to_grid.push(g);
        }
    }
    let nf = fluid_to_grid.len();
    if nf < 8 {
        return Err("3D CFD 해석을 위한 열린 유체 셀이 부족합니다.".into());
    }

    let inv_dx2 = 1.0 / (dx as f64 * dx as f64);
    let inv_dy2 = 1.0 / (dy as f64 * dy as f64);
    let inv_dz2 = 1.0 / (dz as f64 * dz as f64);

    let mut p_row_ptr = Vec::with_capacity(nf + 1);
    let mut p_col_idx = Vec::with_capacity(nf * 7);
    let mut p_values = Vec::with_capacity(nf * 7);
    let mut p_diag = vec![0.0; nf];
    p_row_ptr.push(0);

    for (fi, &g) in fluid_to_grid.iter().enumerate() {
        let ix = g % nx;
        let iy = (g / nx) % ny;
        let iz = g / (nx * ny);
        let mut diag = 0.0;
        let mut row = Vec::with_capacity(7);

        let nbs = [
            (ix > 0, if ix > 0 { g - 1 } else { 0 }, inv_dx2),
            (ix + 1 < nx, if ix + 1 < nx { g + 1 } else { 0 }, inv_dx2),
            (iy > 0, if iy > 0 { g - nx } else { 0 }, inv_dy2),
            (iy + 1 < ny, if iy + 1 < ny { g + nx } else { 0 }, inv_dy2),
            (iz > 0, if iz > 0 { g - nx * ny } else { 0 }, inv_dz2),
            (
                iz + 1 < nz,
                if iz + 1 < nz { g + nx * ny } else { 0 },
                inv_dz2,
            ),
        ];
        for (in_bounds, ng, coeff) in nbs {
            if in_bounds {
                let nfi = grid_to_fluid[ng];
                if nfi != usize::MAX {
                    row.push((nfi, -coeff));
                    diag += coeff;
                }
            }
        }
        // Dirichlet p = 0 at outlet / top open boundary so Poisson system is strictly SPD
        let is_outlet = match cfg.axis {
            CfdFlowAxis::PosX => ix + 1 == nx || iz + 1 == nz,
            CfdFlowAxis::NegX => ix == 0 || iz + 1 == nz,
            CfdFlowAxis::PosY => iy + 1 == ny || iz + 1 == nz,
            CfdFlowAxis::NegY => iy == 0 || iz + 1 == nz,
        };
        if is_outlet {
            diag += 2.0 * inv_dx2.max(inv_dy2).max(inv_dz2);
        }
        if diag < 1e-12 {
            diag = 1.0;
        }
        row.push((fi, diag));
        row.sort_by_key(|&(c, _)| c);
        p_diag[fi] = diag;
        for (c, v) in row {
            p_col_idx.push(c);
            p_values.push(v);
        }
        p_row_ptr.push(p_col_idx.len());
    }

    let p_mat = CsrMatrixRef {
        n: nf,
        row_ptr: &p_row_ptr,
        col_idx: &p_col_idx,
        values: &p_values,
        diag: &p_diag,
    };

    // Initialize velocity field
    let dir = cfg.axis.dir_vec();
    let u_in = cfg.inlet_velocity_m_s.max(0.0);
    let mut u = vec![0.0_f64; n_tot];
    let mut v = vec![0.0_f64; n_tot];
    let mut w = vec![0.0_f64; n_tot];
    for g in 0..n_tot {
        if !is_solid[g] {
            u[g] = dir[0] as f64 * u_in;
            v[g] = dir[1] as f64 * u_in;
            w[g] = dir[2] as f64 * u_in;
        }
    }

    let mut u_star = u.clone();
    let mut v_star = v.clone();
    let mut w_star = w.clone();
    let mut t_next = t_fluid.clone();
    let mut p_fluid = vec![0.0_f64; nf];
    let mut rhs_p = vec![0.0_f64; nf];

    let h_min = (dx.min(dy).min(dz) as f64).max(1e-4);
    let u_char = u_in.max(0.35);
    // Effective turbulent mixing-length viscosity for stability on coarse engineering grids
    let nu_eff = cfg.nu_m2_s + 0.04 * u_char * h_min;
    let alpha_eff = cfg.alpha_m2_s + 0.045 * u_char * h_min;
    let dt_adv = 0.35 * h_min / u_char;
    let dt_diff = 0.14 * h_min * h_min / nu_eff.max(alpha_eff).max(1e-6);
    let dt = dt_adv.min(dt_diff).clamp(1e-4, 0.05);
    let g_acc = 9.81_f64;

    let dxf = dx as f64;
    let dyf = dy as f64;
    let dzf = dz as f64;

    // Fractional-step Chorin Projection Navier-Stokes marching
    let n_steps = cfg.n_steps.clamp(8, 60);
    for _step in 0..n_steps {
        // 1. Predict intermediate velocity (u*, v*, w*) via upwind advection + viscous diffusion + Boussinesq buoyancy
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let g = idx(ix, iy, iz);
                    if is_solid[g] {
                        u_star[g] = 0.0;
                        v_star[g] = 0.0;
                        w_star[g] = 0.0;
                        continue;
                    }
                    // Apply inlet Dirichlet velocity
                    let is_inlet = match cfg.axis {
                        CfdFlowAxis::PosX => ix == 0,
                        CfdFlowAxis::NegX => ix + 1 == nx,
                        CfdFlowAxis::PosY => iy == 0,
                        CfdFlowAxis::NegY => iy + 1 == ny,
                    };
                    if is_inlet && u_in > 1e-6 {
                        u_star[g] = dir[0] as f64 * u_in;
                        v_star[g] = dir[1] as f64 * u_in;
                        w_star[g] = 0.0;
                        continue;
                    }

                    let uc = u[g];
                    let vc = v[g];
                    let wc = w[g];

                    let gx_m = if ix > 0 { g - 1 } else { g };
                    let gx_p = if ix + 1 < nx { g + 1 } else { g };
                    let gy_m = if iy > 0 { g - nx } else { g };
                    let gy_p = if iy + 1 < ny { g + nx } else { g };
                    let gz_m = if iz > 0 { g - nx * ny } else { g };
                    let gz_p = if iz + 1 < nz { g + nx * ny } else { g };

                    let adv_diff = |field: &[f64]| -> f64 {
                        let fc = field[g];
                        let dfdx = if uc >= 0.0 {
                            (fc - field[gx_m]) / dxf
                        } else {
                            (field[gx_p] - fc) / dxf
                        };
                        let dfdy = if vc >= 0.0 {
                            (fc - field[gy_m]) / dyf
                        } else {
                            (field[gy_p] - fc) / dyf
                        };
                        let dfdz = if wc >= 0.0 {
                            (fc - field[gz_m]) / dzf
                        } else {
                            (field[gz_p] - fc) / dzf
                        };
                        let lap = (field[gx_m] - 2.0 * fc + field[gx_p]) * inv_dx2
                            + (field[gy_m] - 2.0 * fc + field[gy_p]) * inv_dy2
                            + (field[gz_m] - 2.0 * fc + field[gz_p]) * inv_dz2;
                        -(uc * dfdx + vc * dfdy + wc * dfdz) + nu_eff * lap
                    };

                    let f_buoy_z = if cfg.enable_buoyancy {
                        g_acc * cfg.beta_1_k * (t_fluid[g] - cfg.t_inlet_k).clamp(-80.0, 600.0)
                    } else {
                        0.0
                    };

                    u_star[g] = (uc + dt * adv_diff(&u)).clamp(-25.0, 25.0);
                    v_star[g] = (vc + dt * adv_diff(&v)).clamp(-25.0, 25.0);
                    w_star[g] = (wc + dt * (adv_diff(&w) + f_buoy_z)).clamp(-12.0, 12.0);
                }
            }
        }

        // 2. Compute divergence RHS for Pressure Poisson: (-div grad p) = -(rho / dt) * div(u*)
        let scale = cfg.rho_kg_m3 / dt;
        for (fi, &g) in fluid_to_grid.iter().enumerate() {
            let ix = g % nx;
            let iy = (g / nx) % ny;
            let iz = g / (nx * ny);
            let ux_p = if ix + 1 < nx && !is_solid[g + 1] {
                0.5 * (u_star[g] + u_star[g + 1])
            } else if ix + 1 == nx {
                u_star[g]
            } else {
                0.0
            };
            let ux_m = if ix > 0 && !is_solid[g - 1] {
                0.5 * (u_star[g] + u_star[g - 1])
            } else if ix == 0 {
                u_star[g]
            } else {
                0.0
            };
            let vy_p = if iy + 1 < ny && !is_solid[g + nx] {
                0.5 * (v_star[g] + v_star[g + nx])
            } else if iy + 1 == ny {
                v_star[g]
            } else {
                0.0
            };
            let vy_m = if iy > 0 && !is_solid[g - nx] {
                0.5 * (v_star[g] + v_star[g - nx])
            } else if iy == 0 {
                v_star[g]
            } else {
                0.0
            };
            let wz_p = if iz + 1 < nz && !is_solid[g + nx * ny] {
                0.5 * (w_star[g] + w_star[g + nx * ny])
            } else if iz + 1 == nz {
                w_star[g]
            } else {
                0.0
            };
            let wz_m = if iz > 0 && !is_solid[g - nx * ny] {
                0.5 * (w_star[g] + w_star[g - nx * ny])
            } else {
                0.0
            };
            let div = (ux_p - ux_m) / dxf + (vy_p - vy_m) / dyf + (wz_p - wz_m) / dzf;
            rhs_p[fi] = -scale * div;
        }

        // Solve 3D Pressure Poisson via SSOR-PCG
        let _ = solve_spd_pcg(
            &p_mat,
            &rhs_p,
            &mut p_fluid,
            1e-4,
            60,
            LinearPreconditioner::Ssor,
        );

        // 3. Project velocity onto divergence-free space: u = u* - (dt / rho) * grad p
        let dt_over_rho = dt / cfg.rho_kg_m3;
        for (fi, &g) in fluid_to_grid.iter().enumerate() {
            let ix = g % nx;
            let iy = (g / nx) % ny;
            let iz = g / (nx * ny);
            let pc = p_fluid[fi];
            let px_p = if ix + 1 < nx && grid_to_fluid[g + 1] != usize::MAX {
                p_fluid[grid_to_fluid[g + 1]]
            } else if ix + 1 == nx {
                0.0
            } else {
                pc
            };
            let px_m = if ix > 0 && grid_to_fluid[g - 1] != usize::MAX {
                p_fluid[grid_to_fluid[g - 1]]
            } else {
                pc
            };
            let py_p = if iy + 1 < ny && grid_to_fluid[g + nx] != usize::MAX {
                p_fluid[grid_to_fluid[g + nx]]
            } else if iy + 1 == ny {
                0.0
            } else {
                pc
            };
            let py_m = if iy > 0 && grid_to_fluid[g - nx] != usize::MAX {
                p_fluid[grid_to_fluid[g - nx]]
            } else {
                pc
            };
            let pz_p = if iz + 1 < nz && grid_to_fluid[g + nx * ny] != usize::MAX {
                p_fluid[grid_to_fluid[g + nx * ny]]
            } else if iz + 1 == nz {
                0.0
            } else {
                pc
            };
            let pz_m = if iz > 0 && grid_to_fluid[g - nx * ny] != usize::MAX {
                p_fluid[grid_to_fluid[g - nx * ny]]
            } else {
                pc
            };

            let u_cap = u_in.max(1.5) * 4.5;
            let w_cap = u_in.max(1.5) * 3.0;
            u[g] = (u_star[g] - dt_over_rho * (px_p - px_m) / (2.0 * dxf)).clamp(-u_cap, u_cap);
            v[g] = (v_star[g] - dt_over_rho * (py_p - py_m) / (2.0 * dyf)).clamp(-u_cap, u_cap);
            w[g] = (w_star[g] - dt_over_rho * (pz_p - pz_m) / (2.0 * dzf)).clamp(-w_cap, w_cap);
        }

        // 4. Advance 3D Fluid Energy Equation (advection + thermal diffusion from hot solid walls)
        for &g in &fluid_to_grid {
            let ix = g % nx;
            let iy = (g / nx) % ny;
            let iz = g / (nx * ny);
            let is_inlet = match cfg.axis {
                CfdFlowAxis::PosX => ix == 0,
                CfdFlowAxis::NegX => ix + 1 == nx,
                CfdFlowAxis::PosY => iy == 0,
                CfdFlowAxis::NegY => iy + 1 == ny,
            };
            if is_inlet && u_in > 1e-6 {
                t_next[g] = cfg.t_inlet_k;
                continue;
            }
            let tc = t_fluid[g];
            let uc = u[g];
            let vc = v[g];
            let wc = w[g];
            let gx_m = if ix > 0 { g - 1 } else { g };
            let gx_p = if ix + 1 < nx { g + 1 } else { g };
            let gy_m = if iy > 0 { g - nx } else { g };
            let gy_p = if iy + 1 < ny { g + nx } else { g };
            let gz_m = if iz > 0 { g - nx * ny } else { g };
            let gz_p = if iz + 1 < nz { g + nx * ny } else { g };

            let dtdx = if uc >= 0.0 {
                (tc - t_fluid[gx_m]) / dxf
            } else {
                (t_fluid[gx_p] - tc) / dxf
            };
            let dtdy = if vc >= 0.0 {
                (tc - t_fluid[gy_m]) / dyf
            } else {
                (t_fluid[gy_p] - tc) / dyf
            };
            let dtdz = if wc >= 0.0 {
                (tc - t_fluid[gz_m]) / dzf
            } else {
                (t_fluid[gz_p] - tc) / dzf
            };
            let lap_t = (t_fluid[gx_m] - 2.0 * tc + t_fluid[gx_p]) * inv_dx2
                + (t_fluid[gy_m] - 2.0 * tc + t_fluid[gy_p]) * inv_dy2
                + (t_fluid[gz_m] - 2.0 * tc + t_fluid[gz_p]) * inv_dz2;
            t_next[g] = (tc + dt * (-(uc * dtdx + vc * dtdy + wc * dtdz) + alpha_eff * lap_t))
                .clamp(cfg.t_inlet_k - 10.0, sol.t_max_k);
        }
        for &g in &fluid_to_grid {
            t_fluid[g] = t_next[g];
        }
    }

    // Post-process metrics & integrate genuine 3D RK2 streamlines
    let mut velocity_m_s = vec![[0.0_f32; 3]; n_tot];
    let mut pressure_pa = vec![0.0_f32; n_tot];
    let mut max_speed = 0.0_f64;
    let mut max_w = 0.0_f64;
    let mut p_in_sum = 0.0_f64;
    let mut p_in_cnt = 0usize;
    let mut p_out_sum = 0.0_f64;
    let mut p_out_cnt = 0usize;
    let mut t_out_max = cfg.t_inlet_k;
    let mut max_div = 0.0_f64;

    for (fi, &g) in fluid_to_grid.iter().enumerate() {
        let sp = (u[g] * u[g] + v[g] * v[g] + w[g] * w[g]).sqrt();
        max_speed = max_speed.max(sp);
        max_w = max_w.max(w[g]);
        velocity_m_s[g] = [u[g] as f32, v[g] as f32, w[g] as f32];
        pressure_pa[g] = p_fluid[fi] as f32;
        t_out_max = t_out_max.max(t_fluid[g]);

        let ix = g % nx;
        let iy = (g / nx) % ny;
        let iz = g / (nx * ny);
        if ix == 1 {
            p_in_sum += p_fluid[fi];
            p_in_cnt += 1;
        }
        if ix + 2 == nx {
            p_out_sum += p_fluid[fi];
            p_out_cnt += 1;
        }
        if ix > 1
            && ix + 2 < nx
            && iy > 1
            && iy + 2 < ny
            && iz > 1
            && iz + 2 < nz
            && !is_solid[g - 1]
            && !is_solid[g + 1]
            && !is_solid[g - nx]
            && !is_solid[g + nx]
            && !is_solid[g - nx * ny]
            && !is_solid[g + nx * ny]
        {
            let div = ((u[g + 1] - u[g - 1]) / (2.0 * dxf)
                + (v[g + nx] - v[g - nx]) / (2.0 * dyf)
                + (w[g + nx * ny] - w[g - nx * ny]) / (2.0 * dzf))
                .abs();
            max_div = max_div.max(div);
        }
    }

    let dp = ((p_in_sum / p_in_cnt.max(1) as f64) - (p_out_sum / p_out_cnt.max(1) as f64)).abs();
    let temp_k: Vec<f32> = t_fluid.iter().map(|&t| t as f32).collect();
    let streamlines = trace_3d_cfd_streamlines(
        [nx, ny, nz],
        grid_min,
        [dx, dy, dz],
        &is_solid,
        &velocity_m_s,
        &temp_k,
        cfg,
    );

    Ok(Cfd3DSolution {
        dims: [nx, ny, nz],
        grid_min,
        grid_max,
        cell_size: [dx, dy, dz],
        velocity_m_s,
        pressure_pa,
        temp_k,
        max_speed_m_s: max_speed,
        max_buoyancy_w_m_s: max_w,
        pressure_drop_pa: dp,
        max_divergence: max_div,
        t_outlet_max_c: t_out_max - 273.15,
        streamlines,
    })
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

    // Place seeds near inlet (forced) or around warm solid perimeter (natural convection)
    let mut seeds = Vec::new();
    let natural_conv = cfg.inlet_velocity_m_s < 0.05;
    if natural_conv {
        // Two seed layers (low + mid height) on a finer lattice for a richer buoyant plume
        let sy = (ny / 9).max(1);
        let sx = (nx / 9).max(1);
        for iz in [(nz / 4).max(1), (nz / 2).max(1)] {
            for iy in (1..ny - 1).step_by(sy) {
                for ix in (1..nx - 1).step_by(sx) {
                    let g = idx(ix, iy, iz);
                    if !is_solid[g] {
                        seeds.push([
                            grid_min[0] + (ix as f32 + 0.5) * dx,
                            grid_min[1] + (iy as f32 + 0.5) * dy,
                            grid_min[2] + (iz as f32 + 0.5) * dz,
                        ]);
                    }
                }
            }
        }
    } else {
        let sz = (nz / 8).max(1);
        let st = (ny / 11).max(1);
        let ix_seed = if cfg.axis == CfdFlowAxis::NegX {
            nx - 2
        } else {
            1
        };
        for iz in (1..nz - 1).step_by(sz) {
            for iy in (1..ny - 1).step_by(st) {
                if !is_solid[idx(ix_seed, iy, iz)] {
                    seeds.push([
                        grid_min[0] + (ix_seed as f32 + 0.5) * dx,
                        grid_min[1] + (iy as f32 + 0.5) * dy,
                        grid_min[2] + (iz as f32 + 0.5) * dz,
                    ]);
                }
            }
        }
    }

    // Finer arc-length step + RK4 integration for smooth, detailed curved streamlines
    let ds = dx.min(dy).min(dz) * 0.42;
    let vel_field = |p: [f32; 3]| -> Option<[f32; 3]> {
        let (v, _) = sample(p)?;
        let sp = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        (sp >= 1e-3).then_some(v)
    };
    let mut lines = Vec::new();
    for seed in seeds.into_iter().take(120) {
        let mut pts = Vec::new();
        let mut p = seed;
        for _ in 0..180 {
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
            let Some(next) = crate::streamtrace::rk4_unit_step(&vel_field, p, ds, 1.0) else {
                break;
            };
            p = next;
        }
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
        scene.grid_resolution = 16;
        let sol = solve_thermal_3d(&scene).unwrap();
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
}
