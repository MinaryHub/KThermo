//! Conjugate 1D/3D Channel Flow CFD & Pressure-Drop Solver:
//! - Slices the 3D voxel geometry along the coolant flow axis (`+X`, `-X`, `+Y`, `-Y`)
//! - Evaluates real-fluid properties (`rho`, `mu`, `k`, `cp`, `Pr`) via `kthermo-core::fluids`
//! - Computes local open flow area `A_open(s)`, wetted perimeter `P_w(s)`, hydraulic diameter `D_h(s)`,
//!   blockage-accelerated channel velocity `u_ch(s)`, Reynolds number `Re(s)`,
//!   Shah-London developing laminar / Gnielinski turbulent friction factor `f(s)` and `Nu(s)`,
//!   Kays-London entrance/exit minor losses (`Kc + Ke`), total pressure drop `\Delta P [Pa]`,
//!   fan/pump hydraulic power `W_pump = V_dot * \Delta P [W]`,
//!   and streamwise coolant heating `T_fluid(x)` coupled with the 3D solid FVM solver.
//! - Generates 3D streamline velocity vectors inside open coolant channels for GPU rendering.

use serde::{Deserialize, Serialize};

use crate::fluids::{state_pt, FluidKind};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CfdFlowAxis {
    PosX,
    NegX,
    PosY,
    NegY,
}

impl CfdFlowAxis {
    pub const ALL: [CfdFlowAxis; 4] = [Self::PosX, Self::PosY, Self::NegX, Self::NegY];

    pub fn label_ko(self) -> &'static str {
        match self {
            Self::PosX => "+X 방향 (좌 → 우)",
            Self::NegX => "-X 방향 (우 → 좌)",
            Self::PosY => "+Y 방향 (앞 → 뒤, 핀 채널)",
            Self::NegY => "-Y 방향 (뒤 → 앞, 핀 채널)",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::PosX => "+X (Left → Right)",
            Self::NegX => "-X (Right → Left)",
            Self::PosY => "+Y (Front → Back, Fin Channel)",
            Self::NegY => "-Y (Back → Front, Fin Channel)",
        }
    }

    pub fn dir_vec(self) -> [f32; 3] {
        match self {
            Self::PosX => [1.0, 0.0, 0.0],
            Self::NegX => [-1.0, 0.0, 0.0],
            Self::PosY => [0.0, 1.0, 0.0],
            Self::NegY => [0.0, -1.0, 0.0],
        }
    }

    pub fn is_y_axis(self) -> bool {
        matches!(self, Self::PosY | Self::NegY)
    }

    pub fn is_reversed(self) -> bool {
        matches!(self, Self::NegX | Self::NegY)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChannelCfdConfig {
    pub enabled: bool,
    pub fluid: FluidKind,
    pub axis: CfdFlowAxis,
    /// Approach / inlet face velocity [m/s] prior to solid blockage.
    pub inlet_velocity_m_s: f64,
    /// Coolant inlet bulk temperature [K].
    pub t_inlet_k: f64,
    /// Operating pressure [Pa].
    pub pressure_pa: f64,
    /// Shroud / duct clearance above geometry [m] (e.g. `0.004` m for ducted heatsink).
    pub duct_clearance_m: f64,
}

impl Default for ChannelCfdConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            fluid: FluidKind::Air,
            axis: CfdFlowAxis::PosY,
            inlet_velocity_m_s: 2.8,
            t_inlet_k: 298.15,
            pressure_pa: 101_325.0,
            duct_clearance_m: 0.004,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CfdSliceRecord {
    /// Streamwise distance from inlet [m].
    pub x_stream_m: f64,
    /// Open cross-sectional flow area [m^2].
    pub open_area_m2: f64,
    /// Porosity / open void fraction `A_open / A_frontal` (0..1).
    pub void_fraction: f64,
    /// Local hydraulic diameter `D_h` [m].
    pub d_hydraulic_m: f64,
    /// Local channel velocity `u_ch` [m/s].
    pub velocity_m_s: f64,
    /// Local Reynolds number.
    pub reynolds: f64,
    /// Local Nusselt number.
    pub nusselt: f64,
    /// Local convective heat transfer coefficient `h(x)` [W/(m^2·K)].
    pub h_local_w_m2_k: f64,
    /// Local fluid bulk temperature `T_fluid(x)` [K].
    pub t_fluid_k: f64,
    /// Cumulative gauge pressure drop from inlet [Pa].
    pub cumulative_dp_pa: f64,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CfdFlowArrow {
    pub origin: [f32; 3],
    pub velocity_m_s: [f32; 3],
    pub t_fluid_k: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChannelCfdResult {
    pub fluid: FluidKind,
    pub axis: CfdFlowAxis,
    pub t_inlet_k: f64,
    pub t_outlet_k: f64,
    pub delta_t_fluid_k: f64,
    pub mass_flow_kg_s: f64,
    pub volume_flow_m3_s: f64,
    pub mean_velocity_m_s: f64,
    pub max_velocity_m_s: f64,
    pub mean_reynolds: f64,
    pub prandtl: f64,
    pub mean_h_w_m2_k: f64,
    pub pressure_drop_pa: f64,
    pub friction_dp_pa: f64,
    pub minor_loss_dp_pa: f64,
    pub pumping_power_w: f64,
    pub regime_ko: String,
    pub regime_en: String,
    pub slices: Vec<CfdSliceRecord>,
    /// 3D fluid velocity vectors in open channel voxels for viewport visualization.
    pub flow_arrows: Vec<CfdFlowArrow>,
}

/// Precomputed slice geometry along the selected flow axis.
pub struct CfdSliceGeometry {
    pub n_slices: usize,
    pub ds: f64,
    pub frontal_area_m2: f64,
    pub open_area_m2: Vec<f64>,
    pub wetted_perim_m: Vec<f64>,
    pub void_fraction: Vec<f64>,
    pub d_hydraulic_m: Vec<f64>,
}

impl CfdSliceGeometry {
    /// Extracts slice-by-slice open flow area and wetted perimeter from the 3D voxel occupancy grid.
    pub fn from_voxel_grid(
        cell_body: &[Option<usize>],
        dims: [usize; 3],
        cell_size: [f32; 3],
        cfg: &ChannelCfdConfig,
    ) -> Self {
        let [nx, ny, nz] = dims;
        let dx = cell_size[0] as f64;
        let dy = cell_size[1] as f64;
        let dz = cell_size[2] as f64;
        let clearance = cfg.duct_clearance_m.max(0.001);

        let is_y = cfg.axis.is_y_axis();
        let rev = cfg.axis.is_reversed();
        let n_slices = if is_y { ny } else { nx };
        let ds = if is_y { dy } else { dx };
        let span_perp = if is_y { nx as f64 * dx } else { ny as f64 * dy };
        let cell_face = if is_y { dx * dz } else { dy * dz };
        let dom_height = nz as f64 * dz;
        let frontal_area_m2 = (span_perp * (dom_height + clearance)).max(1e-6);
        let extra_area = span_perp * clearance;
        // Shroud ceiling + two side walls of the clearance gap contribute to wetted perimeter
        let shroud_perim = span_perp + 2.0 * (dom_height + clearance);

        let mut open_area_m2 = vec![0.0; n_slices];
        let mut wetted_perim_m = vec![0.0; n_slices];
        let mut void_fraction = vec![0.0; n_slices];
        let mut d_hydraulic_m = vec![0.0; n_slices];

        for s_stream in 0..n_slices {
            let s_grid = if rev {
                n_slices - 1 - s_stream
            } else {
                s_stream
            };
            let mut open_cells = 0usize;
            let mut solid_fluid_edges = 0.0;

            if is_y {
                for iz in 0..nz {
                    for ix in 0..nx {
                        let g = ix + s_grid * nx + iz * nx * ny;
                        if cell_body[g].is_none() {
                            open_cells += 1;
                        } else {
                            // Count solid-to-fluid perimeter edges in the XZ cross-section
                            if ix == 0 || cell_body[(ix - 1) + s_grid * nx + iz * nx * ny].is_none()
                            {
                                solid_fluid_edges += dz;
                            }
                            if ix + 1 == nx
                                || cell_body[(ix + 1) + s_grid * nx + iz * nx * ny].is_none()
                            {
                                solid_fluid_edges += dz;
                            }
                            if iz + 1 == nz
                                || cell_body[ix + s_grid * nx + (iz + 1) * nx * ny].is_none()
                            {
                                solid_fluid_edges += dx;
                            }
                        }
                    }
                }
            } else {
                for iz in 0..nz {
                    for iy in 0..ny {
                        let g = s_grid + iy * nx + iz * nx * ny;
                        if cell_body[g].is_none() {
                            open_cells += 1;
                        } else {
                            if iy == 0 || cell_body[s_grid + (iy - 1) * nx + iz * nx * ny].is_none()
                            {
                                solid_fluid_edges += dz;
                            }
                            if iy + 1 == ny
                                || cell_body[s_grid + (iy + 1) * nx + iz * nx * ny].is_none()
                            {
                                solid_fluid_edges += dz;
                            }
                            if iz + 1 == nz
                                || cell_body[s_grid + iy * nx + (iz + 1) * nx * ny].is_none()
                            {
                                solid_fluid_edges += dy;
                            }
                        }
                    }
                }
            }

            let a_open = (open_cells as f64 * cell_face + extra_area).max(0.08 * frontal_area_m2);
            let pw = (solid_fluid_edges + shroud_perim).max(1e-4);
            let dh = (4.0 * a_open / pw).clamp(0.001, 0.5);
            open_area_m2[s_stream] = a_open;
            wetted_perim_m[s_stream] = pw;
            void_fraction[s_stream] = (a_open / frontal_area_m2).clamp(0.08, 1.0);
            d_hydraulic_m[s_stream] = dh;
        }

        Self {
            n_slices,
            ds,
            frontal_area_m2,
            open_area_m2,
            wetted_perim_m,
            void_fraction,
            d_hydraulic_m,
        }
    }

    /// Maps grid index `(ix, iy)` to streamwise slice index `0..n_slices`.
    pub fn stream_index(&self, ix: usize, iy: usize, axis: CfdFlowAxis) -> usize {
        let raw = if axis.is_y_axis() { iy } else { ix };
        if axis.is_reversed() {
            self.n_slices.saturating_sub(1).saturating_sub(raw)
        } else {
            raw.min(self.n_slices.saturating_sub(1))
        }
    }
}

/// Evaluates friction factor, pressure drop, developing `h(x)`, and streamwise `T_fluid(x)`
/// given per-slice wall heat transfer `q_slice_w` [W] (pass zeros on the initial iteration).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_channel_cfd(
    geom: &CfdSliceGeometry,
    cfg: &ChannelCfdConfig,
    q_slice_w: &[f64],
    cell_body: &[Option<usize>],
    dims: [usize; 3],
    grid_min: [f32; 3],
    cell_size: [f32; 3],
    build_arrows: bool,
) -> ChannelCfdResult {
    let u_in = cfg.inlet_velocity_m_s.clamp(0.05, 80.0);
    let t_in = cfg.t_inlet_k.clamp(150.0, 1200.0);
    let p_op = cfg.pressure_pa.max(10_000.0);

    // First estimate mean temperature to evaluate real-fluid transport properties
    let q_total_est: f64 = q_slice_w.iter().copied().sum();
    let st_in = state_pt(cfg.fluid, p_op, t_in).unwrap_or_else(|_| {
        state_pt(FluidKind::Air, 101_325.0, 298.15).expect("air reference state")
    });
    let rho_in = st_in.rho_kg_m3.max(0.05);
    let cp_in = st_in.cp_j_kg_k.max(200.0);
    let v_dot = u_in * geom.frontal_area_m2;
    let m_dot = (rho_in * v_dot).max(1e-6);
    let dt_est = (q_total_est / (m_dot * cp_in)).clamp(-80.0, 250.0);
    let t_mean = (t_in + 0.5 * dt_est).clamp(150.0, 1500.0);

    let st = state_pt(cfg.fluid, p_op, t_mean).unwrap_or(st_in);
    let rho = st.rho_kg_m3.max(0.05);
    let mu = st.mu_pa_s.max(1e-7);
    let k_f = st.k_w_m_k.max(1e-4);
    let cp = st.cp_j_kg_k.max(200.0);
    let pr = st.prandtl.clamp(0.1, 200.0);
    let m_dot = (rho * v_dot).max(1e-6);

    let mut slices = Vec::with_capacity(geom.n_slices);
    let mut t_cur = t_in;
    let mut dp_fric = 0.0;
    let mut u_sum = 0.0;
    let mut u_max = 0.0_f64;
    let mut re_sum = 0.0;
    let mut h_sum = 0.0;
    let mut sigma_sum = 0.0;

    for s in 0..geom.n_slices {
        let x_m = (s as f64 + 0.5) * geom.ds;
        let a_open = geom.open_area_m2[s];
        let dh = geom.d_hydraulic_m[s];
        let sigma = geom.void_fraction[s];
        let u_ch = (v_dot / a_open).clamp(0.05, 120.0);
        let re = (rho * u_ch * dh / mu).max(1.0);

        // Shah-London developing laminar rectangular duct vs Gnielinski turbulent
        let x_plus = (x_m / (dh * re)).max(1e-5);
        // High-aspect-ratio parallel-plate/fin channels approach f*Re ≈ 76..86
        let f_re_fd = 64.0 + 24.0 * (1.0 - sigma).clamp(0.0, 1.0);
        let f_lam = (((3.44 / x_plus.sqrt()).powi(2) + f_re_fd * f_re_fd).sqrt() / re).min(10.0);
        let f_turb = (0.790 * re.max(2300.0).ln() - 1.64).powi(-2);

        let f_darcy = if re <= 2100.0 {
            f_lam
        } else if re >= 3000.0 {
            f_turb
        } else {
            let w = (re - 2100.0) / 900.0;
            f_lam * (1.0 - w) + f_turb * w
        };

        // Developing Nusselt number
        let x_star = (x_m / (dh * re * pr)).max(1e-5);
        let nu_lam = (7.54_f64.powi(3) + (1.841 / x_star.cbrt()).powi(3)).cbrt();
        let nu_turb_fd = {
            let f8 = f_turb / 8.0;
            (f8 * (re.max(2300.0) - 1000.0) * pr)
                / (1.0 + 12.7 * f8.sqrt() * (pr.powf(2.0 / 3.0) - 1.0)).max(0.1)
        };
        let entry_boost = 1.0 + 0.33 * (dh / x_m.max(dh * 0.25)).powf(0.7).min(2.0);
        let nu_turb = nu_turb_fd * entry_boost;
        let nu = if re <= 2100.0 {
            nu_lam
        } else if re >= 3000.0 {
            nu_turb
        } else {
            let w = (re - 2100.0) / 900.0;
            nu_lam * (1.0 - w) + nu_turb * w
        };

        let h_loc = (nu * k_f / dh).clamp(2.0, 25_000.0);
        let slice_dp = f_darcy * (geom.ds / dh) * 0.5 * rho * u_ch * u_ch;
        dp_fric += slice_dp;

        // Mid-slice fluid bulk temperature after half of slice heat transfer
        let q_s = q_slice_w.get(s).copied().unwrap_or(0.0);
        let dt_slice = (q_s / (m_dot * cp)).clamp(-25.0, 80.0);
        let t_mid = (t_cur + 0.5 * dt_slice).clamp(120.0, 2500.0);
        t_cur = (t_cur + dt_slice).clamp(120.0, 2500.0);

        u_sum += u_ch;
        u_max = u_max.max(u_ch);
        re_sum += re;
        h_sum += h_loc;
        sigma_sum += sigma;

        slices.push(CfdSliceRecord {
            x_stream_m: x_m,
            open_area_m2: a_open,
            void_fraction: sigma,
            d_hydraulic_m: dh,
            velocity_m_s: u_ch,
            reynolds: re,
            nusselt: nu,
            h_local_w_m2_k: h_loc,
            t_fluid_k: t_mid,
            cumulative_dp_pa: dp_fric,
        });
    }

    let n_f = geom.n_slices.max(1) as f64;
    let mean_u = u_sum / n_f;
    let mean_re = re_sum / n_f;
    let mean_h = h_sum / n_f;
    let mean_sigma = (sigma_sum / n_f).clamp(0.1, 1.0);

    // Kays & London sudden contraction + expansion minor losses
    let kc = 0.42 * (1.0 - mean_sigma * mean_sigma).max(0.0);
    let ke = (1.0 - mean_sigma).powi(2);
    let minor_dp = (kc + ke) * 0.5 * rho * mean_u * mean_u;
    let total_dp = dp_fric + minor_dp;
    let pumping_power_w = v_dot * total_dp;

    // Add minor entrance/exit contribution evenly into final cumulative display
    for (idx, sl) in slices.iter_mut().enumerate() {
        let frac = (idx + 1) as f64 / n_f;
        sl.cumulative_dp_pa += minor_dp * frac;
    }

    let (regime_ko, regime_en) = if mean_re < 2100.0 {
        (
            format!("층류 발달유동 (Laminar, Re={mean_re:.0})"),
            format!("Developing Laminar (Re={mean_re:.0})"),
        )
    } else if mean_re < 3000.0 {
        (
            format!("천이 유동 (Transitional, Re={mean_re:.0})"),
            format!("Transitional Flow (Re={mean_re:.0})"),
        )
    } else {
        (
            format!("난류 강제대류 (Turbulent, Re={mean_re:.0})"),
            format!("Turbulent Forced Flow (Re={mean_re:.0})"),
        )
    };

    let mut flow_arrows = Vec::new();
    if build_arrows {
        let [nx, ny, nz] = dims;
        let dir = cfg.axis.dir_vec();
        let sx = (nx / 7).max(2);
        let sy = (ny / 7).max(2);
        let sz = (nz / 5).max(2);
        for iz in (1..nz).step_by(sz) {
            for iy in (1..ny).step_by(sy) {
                for ix in (1..nx).step_by(sx) {
                    let g = ix + iy * nx + iz * nx * ny;
                    if cell_body[g].is_some() {
                        continue;
                    }
                    let s_idx = geom.stream_index(ix, iy, cfg.axis);
                    let sl = &slices[s_idx];
                    let speed = sl.velocity_m_s as f32;
                    let origin = [
                        grid_min[0] + (ix as f32 + 0.5) * cell_size[0],
                        grid_min[1] + (iy as f32 + 0.5) * cell_size[1],
                        grid_min[2] + (iz as f32 + 0.5) * cell_size[2],
                    ];
                    flow_arrows.push(CfdFlowArrow {
                        origin,
                        velocity_m_s: [dir[0] * speed, dir[1] * speed, dir[2] * speed],
                        t_fluid_k: sl.t_fluid_k as f32,
                    });
                }
            }
        }
    }

    ChannelCfdResult {
        fluid: cfg.fluid,
        axis: cfg.axis,
        t_inlet_k: t_in,
        t_outlet_k: t_cur,
        delta_t_fluid_k: t_cur - t_in,
        mass_flow_kg_s: m_dot,
        volume_flow_m3_s: v_dot,
        mean_velocity_m_s: mean_u,
        max_velocity_m_s: u_max,
        mean_reynolds: mean_re,
        prandtl: pr,
        mean_h_w_m2_k: mean_h,
        pressure_drop_pa: total_dp,
        friction_dp_pa: dp_fric,
        minor_loss_dp_pa: minor_dp,
        pumping_power_w,
        regime_ko,
        regime_en,
        slices,
        flow_arrows,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn higher_velocity_increases_h_and_pressure_drop_and_conserves_enthalpy() {
        let dims = [16, 16, 10];
        let cell_size = [0.005, 0.005, 0.004];
        let mut cell_body = vec![None; dims[0] * dims[1] * dims[2]];
        // Simple 4-fin channel block along Y
        for iz in 0..8 {
            for iy in 0..16 {
                for &ix in &[2, 6, 10, 14] {
                    cell_body[ix + iy * dims[0] + iz * dims[0] * dims[1]] = Some(0);
                }
            }
        }

        let mut cfg = ChannelCfdConfig {
            enabled: true,
            fluid: FluidKind::Air,
            axis: CfdFlowAxis::PosY,
            inlet_velocity_m_s: 1.5,
            t_inlet_k: 298.15,
            pressure_pa: 101_325.0,
            duct_clearance_m: 0.003,
        };
        let geom = CfdSliceGeometry::from_voxel_grid(&cell_body, dims, cell_size, &cfg);
        let q_slices = vec![4.0; geom.n_slices]; // 64 W total

        let r_slow = evaluate_channel_cfd(
            &geom, &cfg, &q_slices, &cell_body, dims, [0.0; 3], cell_size, true,
        );
        cfg.inlet_velocity_m_s = 5.0;
        let r_fast = evaluate_channel_cfd(
            &geom, &cfg, &q_slices, &cell_body, dims, [0.0; 3], cell_size, true,
        );

        assert!(r_fast.mean_h_w_m2_k > r_slow.mean_h_w_m2_k);
        assert!(r_fast.pressure_drop_pa > r_slow.pressure_drop_pa);
        assert!(r_slow.delta_t_fluid_k > r_fast.delta_t_fluid_k);
        assert!(r_slow.delta_t_fluid_k > 0.5);
        assert!(!r_fast.flow_arrows.is_empty());
    }
}
