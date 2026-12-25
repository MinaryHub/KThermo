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

use crate::fluids::{saturation_temperature, state_pt, FluidKind};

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

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CfdStreamPoint {
    pub pos: [f32; 3],
    pub speed_m_s: f32,
    pub t_fluid_k: f32,
    /// Normalized arc-length coordinate `0.0..=1.0` from inlet to exit along this streamline.
    pub arc_norm: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CfdStreamline {
    pub points: Vec<CfdStreamPoint>,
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
    /// Continuous RK2-integrated 3D streamlines with boundary-layer profile, obstacle deflection, and thermal buoyancy.
    #[serde(default)]
    pub streamlines: Vec<CfdStreamline>,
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
    /// Area-weighted aspect ratio `short / long` (`0..=1`) of the open passages in each slice
    /// (`1` = square duct, `-> 0` = parallel plates / deep fin channel).
    pub aspect_ratio: Vec<f64>,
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
        let [dx, dy, dz] = cell_size.map(f64::from);
        let is_y = cfg.axis.is_y_axis();
        // Transverse axis `t` (X for a Y-directed flow and vice versa)
        let (n_slices, ds, nt, dt) = if is_y {
            (ny, dy, nx, dx)
        } else {
            (nx, dx, ny, dy)
        };
        Self::from_cross_sections(
            n_slices,
            ds,
            &vec![dt; nt],
            &vec![dz; nz],
            cfg,
            |s, it, iz| {
                let (ix, iy) = if is_y { (it, s) } else { (s, it) };
                cell_body[ix + iy * nx + iz * nx * ny].is_none()
            },
        )
    }

    /// Geometry of `n_slices` slices of thickness `ds` from their cross-sections. `widths_t` and
    /// `widths_z` are the cell sizes across the flow, which may differ from cell to cell, and
    /// `is_open(slice, it, iz)` tells whether fluid passes a cell (slices in grid order).
    pub fn from_cross_sections(
        n_slices: usize,
        ds: f64,
        widths_t: &[f64],
        widths_z: &[f64],
        cfg: &ChannelCfdConfig,
        is_open: impl Fn(usize, usize, usize) -> bool,
    ) -> Self {
        // `0` is a legitimate input: fins touching the shroud (fully ducted, no top bypass).
        let clearance = cfg.duct_clearance_m.max(0.0);
        let rev = cfg.axis.is_reversed();
        let (nt, nz) = (widths_t.len(), widths_z.len());
        let span_perp: f64 = widths_t.iter().sum();
        let dom_height: f64 = widths_z.iter().sum();
        let frontal_area_m2 = (span_perp * (dom_height + clearance)).max(1e-12);
        let extra_area = span_perp * clearance;

        let mut open_area_m2 = vec![0.0; n_slices];
        let mut wetted_perim_m = vec![0.0; n_slices];
        let mut void_fraction = vec![0.0; n_slices];
        let mut d_hydraulic_m = vec![0.0; n_slices];
        let mut aspect_ratio = vec![0.0; n_slices];

        let mut open = vec![false; nt * nz];
        let mut run_h = vec![0.0_f64; nt * nz];
        for s_stream in 0..n_slices {
            let s_grid = if rev {
                n_slices - 1 - s_stream
            } else {
                s_stream
            };
            for iz in 0..nz {
                for it in 0..nt {
                    open[it + iz * nt] = is_open(s_grid, it, iz);
                }
            }

            // Wetted perimeter = the whole outline of the open cross-section: every edge between an
            // open cell and a solid cell or a duct wall (floor and side walls), plus the clearance
            // strip under the shroud (ceiling, its two sides, and the solid tops below it).
            let mut cell_area = 0.0;
            let mut perim = 0.0;
            for (iz, &dz) in widths_z.iter().enumerate() {
                for (it, &dt) in widths_t.iter().enumerate() {
                    if !open[it + iz * nt] {
                        continue;
                    }
                    cell_area += dt * dz;
                    if it == 0 || !open[it - 1 + iz * nt] {
                        perim += dz;
                    }
                    if it + 1 == nt || !open[it + 1 + iz * nt] {
                        perim += dz;
                    }
                    if iz == 0 || !open[it + (iz - 1) * nt] {
                        perim += dt;
                    }
                    if iz + 1 < nz && !open[it + (iz + 1) * nt] {
                        perim += dt;
                    }
                }
            }
            for (it, &dt) in widths_t.iter().enumerate() {
                let top_open = nz > 0 && open[it + (nz - 1) * nt];
                if clearance > 0.0 {
                    perim += dt; // shroud ceiling
                    if !top_open {
                        perim += dt; // solid top facing the bypass gap
                    }
                } else if top_open {
                    perim += dt; // shroud directly on top of the open channel
                }
            }
            perim += 2.0 * clearance;

            // Area-weighted passage aspect ratio from the local open run lengths (width x height).
            for iz in 0..nz {
                let mut it = 0;
                while it < nt {
                    let start = it;
                    while it < nt && open[it + iz * nt] {
                        it += 1;
                    }
                    let width: f64 = widths_t[start..it].iter().sum();
                    run_h[start + iz * nt..it + iz * nt].fill(width);
                    it += 1;
                }
            }
            let mut alpha_sum = 0.0;
            for (it, &dt) in widths_t.iter().enumerate() {
                let mut iz = 0;
                let mut top_run = 0.0;
                while iz < nz {
                    let start = iz;
                    while iz < nz && open[it + iz * nt] {
                        iz += 1;
                    }
                    let mut height: f64 = widths_z[start..iz].iter().sum();
                    if iz == nz {
                        top_run = height;
                        height += clearance;
                    }
                    for k in start..iz {
                        let w = run_h[it + k * nt];
                        alpha_sum += dt * widths_z[k] * w.min(height) / w.max(height).max(1e-12);
                    }
                    iz += 1;
                }
                let gap_h = clearance + top_run;
                alpha_sum +=
                    clearance * dt * span_perp.min(gap_h) / span_perp.max(gap_h).max(1e-12);
            }

            let a_geo = cell_area + extra_area;
            // A fully blocked slice still needs a finite area: keep an 8 % leakage path.
            let a_open = a_geo.max(0.08 * frontal_area_m2);
            let pw = if perim > 0.0 {
                perim
            } else {
                2.0 * (span_perp + dom_height + clearance)
            };
            open_area_m2[s_stream] = a_open;
            wetted_perim_m[s_stream] = pw;
            void_fraction[s_stream] = (a_open / frontal_area_m2).clamp(0.08, 1.0);
            d_hydraulic_m[s_stream] = (4.0 * a_open / pw.max(1e-9)).max(1e-6);
            aspect_ratio[s_stream] = if a_geo > 0.0 {
                (alpha_sum / a_geo).clamp(0.0, 1.0)
            } else {
                0.0
            };
        }

        Self {
            n_slices,
            ds,
            frontal_area_m2,
            open_area_m2,
            wetted_perim_m,
            void_fraction,
            d_hydraulic_m,
            aspect_ratio,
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

/// Fully developed laminar Fanning `f Re` of a rectangular duct with aspect ratio `alpha = short/long`
/// (Shah & London 1978, eq. 341): `24` for parallel plates, `14.23` for a square duct.
fn shah_london_f_re(alpha: f64) -> f64 {
    let a = alpha.clamp(0.0, 1.0);
    24.0 * (1.0 - a * (1.3553 - a * (1.9467 - a * (1.7012 - a * (0.9564 - 0.2537 * a)))))
}

/// Fully developed laminar `Nu_T` (all walls at one temperature) of a rectangular duct
/// (Shah & London 1978, eq. 346): `7.541` for parallel plates, `2.976` for a square duct.
fn shah_london_nu_t(alpha: f64) -> f64 {
    let a = alpha.clamp(0.0, 1.0);
    7.541 * (1.0 - a * (2.610 - a * (4.970 - a * (5.119 - a * (2.702 - 0.548 * a)))))
}

/// Length-averaged Fanning `f_app Re` between the inlet and `x_plus = x / (D_h Re)` for a developing
/// laminar flow (Shah 1978, `K(inf)` and `C'` tabulated for rectangular ducts by Shah & London).
pub(crate) fn shah_apparent_f_re(x_plus: f64, alpha: f64) -> f64 {
    const TAB: [(f64, f64, f64); 4] = [
        (0.0, 0.674, 2.9e-5),
        (0.2, 0.931, 7.6e-5),
        (0.5, 1.28, 2.1e-4),
        (1.0, 1.43, 2.9e-4),
    ];
    let a = alpha.clamp(0.0, 1.0);
    let k = TAB[1..].iter().position(|t| a <= t.0).unwrap_or(2);
    let (lo, hi) = (TAB[k], TAB[k + 1]);
    let w = (a - lo.0) / (hi.0 - lo.0);
    let k_inf = lo.1 + w * (hi.1 - lo.1);
    let c = lo.2 + w * (hi.2 - lo.2);
    let x = x_plus.max(1e-12);
    let entry = 3.44 / x.sqrt();
    entry + (k_inf / (4.0 * x) + shah_london_f_re(a) - entry) / (1.0 + c / (x * x))
}

/// Length-averaged laminar Nusselt number between the inlet and `x_star = x / (D_h Re Pr)`.
/// Parallel plates follow Stephan's simultaneously developing solution; the thermal boundary layer near
/// the inlet does not feel the duct shape, so other aspect ratios only swap the fully developed level.
pub(crate) fn laminar_mean_nusselt(x_star: f64, pr: f64, alpha: f64) -> f64 {
    const NU_PLATES: f64 = 7.541;
    let x = x_star.max(1e-12);
    let entrance = 0.024 * x.powf(-1.14) / (1.0 + 0.0358 * pr.powf(0.17) * x.powf(-0.64));
    let nu_fd = shah_london_nu_t(alpha);
    (nu_fd * nu_fd + entrance * (entrance + 2.0 * NU_PLATES)).sqrt()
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

    // A coolant that enters as a liquid stays a liquid here: boiling is not modelled, so evaluating
    // steam properties past saturation would only blow the channel velocity up ~1000x.
    let t_sat = saturation_temperature(cfg.fluid, p_op).ok();
    let boils = t_sat.is_some_and(|ts| t_in < ts && t_in + 2.0 * (t_mean - t_in) > ts);
    let t_prop = match t_sat {
        Some(ts) if t_in < ts => t_mean.min(ts - 0.5).max(t_in),
        _ => t_mean,
    };
    let st = state_pt(cfg.fluid, p_op, t_prop).unwrap_or(st_in);
    let rho = st.rho_kg_m3.max(0.05);
    let mu = st.mu_pa_s.max(1e-7);
    let k_f = st.k_w_m_k.max(1e-4);
    let cp = st.cp_j_kg_k.max(200.0);
    let pr = st.prandtl.clamp(0.1, 200.0);
    // Mass is conserved along the duct: `m_dot` is fixed by the inlet state, the heated gas then
    // speeds up by `rho_in / rho`.
    let v_dot_ch = m_dot / rho;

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
        let alpha = geom.aspect_ratio.get(s).copied().unwrap_or(0.0);
        let u_ch = v_dot_ch / a_open;
        let re = (rho * u_ch * dh / mu).max(1.0);
        let (x1, x2) = (s as f64 * geom.ds, (s as f64 + 1.0) * geom.ds);
        // The entrance correlations are averages from the inlet to `x`; the share of one slice is the
        // difference of `x * average(x)` over it, which makes the channel total independent of slicing.
        let slice_mean = |avg_to: &dyn Fn(f64) -> f64| -> f64 {
            let head = if x1 > 0.0 { x1 * avg_to(x1) } else { 0.0 };
            (x2 * avg_to(x2) - head) / (x2 - x1).max(1e-12)
        };

        // Shah-London developing laminar rectangular duct vs Petukhov turbulent (Darcy friction factor)
        let f_lam = 4.0 * slice_mean(&|x| shah_apparent_f_re(x / (dh * re), alpha)) / re;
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
        let nu_lam = slice_mean(&|x| laminar_mean_nusselt(x / (dh * re * pr), pr, alpha));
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

        let h_loc = (nu * k_f / dh).clamp(2.0, 1.0e6);
        let slice_dp = f_darcy * (geom.ds / dh) * 0.5 * rho * u_ch * u_ch;
        dp_fric += slice_dp;

        // Mid-slice fluid bulk temperature after half of slice heat transfer
        let q_s = q_slice_w.get(s).copied().unwrap_or(0.0);
        let dt_slice = q_s / (m_dot * cp);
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

    let (mut regime_ko, mut regime_en) = if mean_re < 2100.0 {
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
    if boils {
        regime_ko.push_str(" ⚠ 냉매 포화온도 초과 (비등 미모델링)");
        regime_en.push_str(" ⚠ coolant exceeds saturation (boiling not modelled)");
    }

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

    let streamlines = if build_arrows {
        build_cfd_streamlines(cfg, geom, dims, grid_min, cell_size, cell_body, &slices)
    } else {
        Vec::new()
    };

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
        streamlines,
    }
}

/// Computes a fast 2-pass 3D wall-distance field (`0.0` in solids, positive in open coolant)
/// and integrates smooth RK2 3D streamlines with boundary-layer profile, fin-channel obstacle
/// deflection, thermal buoyancy rise, and upstream-entry / downstream-wake extensions.
fn build_cfd_streamlines(
    cfg: &ChannelCfdConfig,
    geom: &CfdSliceGeometry,
    dims: [usize; 3],
    grid_min: [f32; 3],
    cell_size: [f32; 3],
    cell_body: &[Option<usize>],
    slices: &[CfdSliceRecord],
) -> Vec<CfdStreamline> {
    let [nx, ny, nz] = dims;
    let n_tot = nx * ny * nz;
    if n_tot == 0 || slices.is_empty() {
        return Vec::new();
    }

    // 1. 2-pass Chamfer 3D wall-distance transform (in voxel units)
    let mut dist = vec![0.0_f32; n_tot];
    let inf = (nx + ny + nz) as f32;
    for g in 0..n_tot {
        dist[g] = if cell_body[g].is_some() { 0.0 } else { inf };
    }
    let idx3 = |ix: usize, iy: usize, iz: usize| ix + iy * nx + iz * nx * ny;
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let g = idx3(ix, iy, iz);
                if dist[g] == 0.0 {
                    continue;
                }
                let mut d = dist[g];
                if ix > 0 {
                    d = d.min(dist[idx3(ix - 1, iy, iz)] + 1.0);
                }
                if iy > 0 {
                    d = d.min(dist[idx3(ix, iy - 1, iz)] + 1.0);
                }
                if iz > 0 {
                    d = d.min(dist[idx3(ix, iy, iz - 1)] + 1.0);
                }
                dist[g] = d;
            }
        }
    }
    for iz in (0..nz).rev() {
        for iy in (0..ny).rev() {
            for ix in (0..nx).rev() {
                let g = idx3(ix, iy, iz);
                if dist[g] == 0.0 {
                    continue;
                }
                let mut d = dist[g];
                if ix + 1 < nx {
                    d = d.min(dist[idx3(ix + 1, iy, iz)] + 1.0);
                }
                if iy + 1 < ny {
                    d = d.min(dist[idx3(ix, iy + 1, iz)] + 1.0);
                }
                if iz + 1 < nz {
                    d = d.min(dist[idx3(ix, iy, iz + 1)] + 1.0);
                }
                dist[g] = d;
            }
        }
    }

    // Clamp distance to realistic boundary-layer radius (~4 cells)
    let mut max_d = 1.0_f32;
    for v in &mut dist {
        if *v >= inf * 0.5 {
            *v = 4.0;
        }
        *v = v.min(4.5);
        max_d = max_d.max(*v);
    }

    let grid_max = [
        grid_min[0] + nx as f32 * cell_size[0],
        grid_min[1] + ny as f32 * cell_size[1],
        grid_min[2] + nz as f32 * cell_size[2],
    ];
    let domain_len = [
        (grid_max[0] - grid_min[0]).max(1e-4),
        (grid_max[1] - grid_min[1]).max(1e-4),
        (grid_max[2] - grid_min[2]).max(1e-4),
    ];
    let stream_len = if cfg.axis.is_y_axis() {
        domain_len[1]
    } else {
        domain_len[0]
    };
    let dir = cfg.axis.dir_vec();
    let t_in = slices.first().map(|s| s.t_fluid_k as f32).unwrap_or(298.15);
    let t_out = slices.last().map(|s| s.t_fluid_k as f32).unwrap_or(t_in);
    let dt_span = (t_out - t_in).abs().max(0.5);
    let u_inlet = cfg.inlet_velocity_m_s.max(0.1) as f32;

    // Trilinear wall-distance sampler (returns positive outside domain)
    let sample_dist = |p: [f32; 3]| -> f32 {
        let fx = (p[0] - grid_min[0]) / cell_size[0] - 0.5;
        let fy = (p[1] - grid_min[1]) / cell_size[1] - 0.5;
        let fz = (p[2] - grid_min[2]) / cell_size[2] - 0.5;
        if fx < -0.5
            || fy < -0.5
            || fz < -0.5
            || fx > nx as f32 - 0.5
            || fy > ny as f32 - 0.5
            || fz > nz as f32 - 0.5
        {
            return max_d;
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
        let c00 = dist[idx3(x0, y0, z0)] * (1.0 - tx) + dist[idx3(x1, y0, z0)] * tx;
        let c10 = dist[idx3(x0, y1, z0)] * (1.0 - tx) + dist[idx3(x1, y1, z0)] * tx;
        let c01 = dist[idx3(x0, y0, z1)] * (1.0 - tx) + dist[idx3(x1, y0, z1)] * tx;
        let c11 = dist[idx3(x0, y1, z1)] * (1.0 - tx) + dist[idx3(x1, y1, z1)] * tx;
        let c0 = c00 * (1.0 - ty) + c10 * ty;
        let c1 = c01 * (1.0 - ty) + c11 * ty;
        c0 * (1.0 - tz) + c1 * tz
    };

    // Continuous 3D velocity & fluid-temperature evaluator
    let sample_vel_temp = |p: [f32; 3]| -> ([f32; 3], f32) {
        // Compute normalized streamwise coordinate `s_norm` in [-0.25..1.25]
        let s_raw = if cfg.axis.is_y_axis() {
            let f = (p[1] - grid_min[1]) / domain_len[1];
            if cfg.axis.is_reversed() {
                1.0 - f
            } else {
                f
            }
        } else {
            let f = (p[0] - grid_min[0]) / domain_len[0];
            if cfg.axis.is_reversed() {
                1.0 - f
            } else {
                f
            }
        };

        let (u_base, t_fl) = if s_raw <= 0.0 {
            let blend = (s_raw / -0.22).clamp(0.0, 1.0);
            let u0 = slices[0].velocity_m_s as f32;
            (u0 * (1.0 - blend) + u_inlet * blend, t_in)
        } else if s_raw >= 1.0 {
            let blend = ((s_raw - 1.0) / 0.25).clamp(0.0, 1.0);
            let u_end = slices
                .last()
                .map(|s| s.velocity_m_s as f32)
                .unwrap_or(u_inlet);
            (u_end * (1.0 - 0.35 * blend) + u_inlet * 0.35 * blend, t_out)
        } else {
            let sf = s_raw * (slices.len().saturating_sub(1)) as f32;
            let i0 = (sf.floor() as usize).min(slices.len() - 1);
            let i1 = (i0 + 1).min(slices.len() - 1);
            let w = sf - i0 as f32;
            let u = slices[i0].velocity_m_s as f32 * (1.0 - w) + slices[i1].velocity_m_s as f32 * w;
            let tf = slices[i0].t_fluid_k as f32 * (1.0 - w) + slices[i1].t_fluid_k as f32 * w;
            (u, tf)
        };

        let d_here = sample_dist(p);
        let bl_frac = (d_here / (max_d * 0.65).max(0.8)).clamp(0.0, 1.0);
        // Smooth boundary-layer velocity profile: slower near walls, accelerated in channel core
        let smooth_bl = bl_frac * bl_frac * (3.0 - 2.0 * bl_frac);
        let u_stream = u_base * (0.38 + 0.78 * smooth_bl);

        // Compute wall-distance gradient ahead of the particle for smooth obstacle deflection
        let eps_x = cell_size[0] * 0.85;
        let eps_y = cell_size[1] * 0.85;
        let eps_z = cell_size[2] * 0.85;
        let look = [
            p[0] + dir[0] * cell_size[0] * 0.9,
            p[1] + dir[1] * cell_size[1] * 0.9,
            p[2] + dir[2] * cell_size[2] * 0.9,
        ];
        let d_ahead = sample_dist(look);
        let gx = (sample_dist([look[0] + eps_x, look[1], look[2]])
            - sample_dist([look[0] - eps_x, look[1], look[2]]))
            / (2.0 * eps_x);
        let gy = (sample_dist([look[0], look[1] + eps_y, look[2]])
            - sample_dist([look[0], look[1] - eps_y, look[2]]))
            / (2.0 * eps_y);
        let gz = (sample_dist([look[0], look[1], look[2] + eps_z])
            - sample_dist([look[0], look[1], look[2] - eps_z]))
            / (2.0 * eps_z);

        // Repel smoothly from solid obstacles & channel walls (strongest when d_ahead is small)
        let repel_w = ((1.8 - d_ahead).max(0.0) / 1.8).powi(2) * u_base * 0.42;
        let g_norm = (gx * gx + gy * gy + gz * gz).sqrt().max(1e-4);
        let (rx, ry, rz) = (
            (gx / g_norm) * repel_w,
            (gy / g_norm) * repel_w,
            (gz / g_norm) * repel_w,
        );

        // Gentle thermal buoyancy lift (+Z) as fluid warms along heated fins + graceful wake plume
        let warm_frac = ((t_fl - t_in) / dt_span).clamp(0.0, 1.0);
        let wake_boost = if s_raw > 0.80 {
            1.0 + ((s_raw - 0.80) / 0.40).clamp(0.0, 1.0) * 1.9
        } else {
            1.0
        };
        let v_buoy_z = u_base * 0.145 * warm_frac * wake_boost;

        // Subtle aerodynamic intake convergence (upstream) and buoyant wake expansion (downstream)
        let cross_coord = if cfg.axis.is_y_axis() {
            (p[0] - 0.5 * (grid_min[0] + grid_max[0])) / domain_len[0]
        } else {
            (p[1] - 0.5 * (grid_min[1] + grid_max[1])) / domain_len[1]
        };
        let intake_funnel = if s_raw < 0.06 {
            let inf_w = ((0.06 - s_raw) / 0.24).clamp(0.0, 1.0);
            -cross_coord * inf_w * u_base * 0.14
        } else {
            0.0
        };
        let wake_swirl = if s_raw > 0.90 {
            let ws = ((s_raw - 0.90) * 5.0).min(1.0);
            cross_coord * ws * u_base * 0.22
        } else {
            0.0
        };
        let intake_dip_z = if s_raw < 0.04 && p[2] > grid_max[2] - cell_size[2] {
            let w = ((0.04 - s_raw) / 0.22).clamp(0.0, 1.0);
            -u_base * 0.09 * w
        } else {
            0.0
        };

        let mut vx = dir[0] * u_stream + rx;
        let mut vy = dir[1] * u_stream + ry;
        let vz = dir[2] * u_stream + rz + v_buoy_z + intake_dip_z;
        if cfg.axis.is_y_axis() {
            vx += intake_funnel + wake_swirl;
        } else {
            vy += intake_funnel + wake_swirl;
        }

        ([vx, vy, vz], t_fl)
    };

    // 2. Discover clean open-channel seed points across the cross-section + over-fin bypass ribbons
    let mut seeds: Vec<[f32; 3]> = Vec::new();
    let entry_pad = stream_len * 0.20;
    let exit_pad = stream_len * 0.28;

    // Sample mid-stream cross-section to find genuine open fin channels, then project seeds upstream
    let s_probe = (geom.n_slices / 2).min(geom.n_slices.saturating_sub(1));
    let mut channel_candidates: Vec<(f32, f32, f32)> = Vec::new(); // (dist, trans_coord, z_coord)

    if cfg.axis.is_y_axis() {
        let iy = if cfg.axis.is_reversed() {
            ny.saturating_sub(1).saturating_sub(s_probe)
        } else {
            s_probe
        };
        let sx = (nx / 10).max(1);
        let sz = (nz / 4).max(1);
        for iz in (1..nz).step_by(sz) {
            for ix in (1..nx).step_by(sx) {
                let d = dist[idx3(ix, iy, iz)];
                if d >= 0.75 {
                    let x = grid_min[0] + (ix as f32 + 0.5) * cell_size[0];
                    let z = grid_min[2] + (iz as f32 + 0.5) * cell_size[2];
                    channel_candidates.push((d, x, z));
                }
            }
        }
    } else {
        let ix = if cfg.axis.is_reversed() {
            nx.saturating_sub(1).saturating_sub(s_probe)
        } else {
            s_probe
        };
        let sy = (ny / 10).max(1);
        let sz = (nz / 4).max(1);
        for iz in (1..nz).step_by(sz) {
            for iy in (1..ny).step_by(sy) {
                let d = dist[idx3(ix, iy, iz)];
                if d >= 0.75 {
                    let y = grid_min[1] + (iy as f32 + 0.5) * cell_size[1];
                    let z = grid_min[2] + (iz as f32 + 0.5) * cell_size[2];
                    channel_candidates.push((d, y, z));
                }
            }
        }
    }

    // Build a rich pool (~36 channel + 9 bypass) so the UI density slider (35%..150%) can scale cleanly on GPU
    let max_channel_seeds = 36usize;
    let step = (channel_candidates.len() / max_channel_seeds).max(1);
    let make_seed = |trans: f32, z: f32| -> [f32; 3] {
        if cfg.axis.is_y_axis() {
            let y_start = if cfg.axis.is_reversed() {
                grid_max[1] + entry_pad
            } else {
                grid_min[1] - entry_pad
            };
            [trans, y_start, z]
        } else {
            let x_start = if cfg.axis.is_reversed() {
                grid_max[0] + entry_pad
            } else {
                grid_min[0] - entry_pad
            };
            [x_start, trans, z]
        }
    };

    for (k, &(_, trans, z)) in channel_candidates.iter().enumerate() {
        if k % step != 0 || seeds.len() >= max_channel_seeds {
            continue;
        }
        seeds.push(make_seed(trans, z));
    }

    // Add 9 graceful over-fin top-bypass streamlines skimming above the assembly into the buoyant wake
    let (trans_min, trans_len) = if cfg.axis.is_y_axis() {
        (grid_min[0], domain_len[0])
    } else {
        (grid_min[1], domain_len[1])
    };
    let z_bypass = grid_max[2] + (domain_len[2] * 0.08).max(cell_size[2] * 0.65);
    for k in 0..9 {
        let f = (k as f32 + 0.5) / 9.0;
        let trans = trans_min + (0.06 + 0.88 * f) * trans_len;
        seeds.push(make_seed(trans, z_bypass));
    }

    // 3. RK2 Midpoint Integration along each streamline
    let total_travel = stream_len + entry_pad + exit_pad;
    let ds_step = (stream_len / 38.0).max(cell_size[0].min(cell_size[1]) * 0.42);
    let max_steps = ((total_travel / ds_step).ceil() as usize + 6).min(80);

    let mut streamlines = Vec::with_capacity(seeds.len());
    for seed in seeds {
        let mut pts: Vec<CfdStreamPoint> = Vec::with_capacity(max_steps);
        let mut p = seed;
        let mut traveled = 0.0_f32;
        let mut solid_hits = 0usize;

        for _ in 0..max_steps {
            let (v1, t1) = sample_vel_temp(p);
            let sp1 = (v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]).sqrt();
            if sp1 < 1e-4 {
                break;
            }
            pts.push(CfdStreamPoint {
                pos: p,
                speed_m_s: sp1,
                t_fluid_k: t1,
                arc_norm: 0.0,
            });

            // RK2 midpoint step
            let half_dt = 0.5 * ds_step / sp1;
            let mid = [
                p[0] + v1[0] * half_dt,
                p[1] + v1[1] * half_dt,
                p[2] + v1[2] * half_dt,
            ];
            let (v2, _) = sample_vel_temp(mid);
            let sp2 = (v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2])
                .sqrt()
                .max(1e-4);
            let full_dt = ds_step / sp2;
            p = [
                p[0] + v2[0] * full_dt,
                p[1] + v2[1] * full_dt,
                p[2] + v2[2] * full_dt,
            ];
            traveled += ds_step;

            // Keep inside reasonable vertical bounds
            if p[2] < grid_min[2] - domain_len[2] * 0.1 || p[2] > grid_max[2] + domain_len[2] * 0.45
            {
                break;
            }
            // If particle penetrated deep into a solid despite deflection, nudge or stop cleanly
            if sample_dist(p) < 0.08 {
                solid_hits += 1;
                if solid_hits >= 2 {
                    break;
                }
            } else {
                solid_hits = 0;
            }
            if traveled >= total_travel {
                break;
            }
        }

        if pts.len() >= 6 {
            // Normalize arc length 0..1
            let n = pts.len();
            let mut acc = 0.0_f32;
            let mut lens = vec![0.0_f32; n];
            for i in 1..n {
                let dx = pts[i].pos[0] - pts[i - 1].pos[0];
                let dy = pts[i].pos[1] - pts[i - 1].pos[1];
                let dz = pts[i].pos[2] - pts[i - 1].pos[2];
                acc += (dx * dx + dy * dy + dz * dz).sqrt();
                lens[i] = acc;
            }
            let total_l = acc.max(1e-6);
            for i in 0..n {
                pts[i].arc_norm = lens[i] / total_l;
            }
            streamlines.push(CfdStreamline { points: pts });
        }
    }

    streamlines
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
        assert!(
            !r_fast.streamlines.is_empty(),
            "3D curved CFD streamlines should be generated for open fin channels"
        );
        for sl in &r_fast.streamlines {
            assert!(sl.points.len() >= 6);
            assert!(sl.points.first().unwrap().arc_norm <= 0.01);
            assert!(sl.points.last().unwrap().arc_norm >= 0.99);
        }
    }

    // ----- Independent references: Shah & London (1978) laminar ducts, Gnielinski, 1st law -----

    /// Builds an empty (solid-free) rectangular duct along `+Y` whose full height is
    /// `cells * dz + clearance`.
    fn duct_case(
        width_m: f64,
        height_m: f64,
        length_m: f64,
        n_slices: usize,
        cfg: &ChannelCfdConfig,
    ) -> (CfdSliceGeometry, Vec<Option<usize>>, [usize; 3], [f32; 3]) {
        let dims = [8, n_slices, 8];
        let cell = [
            (width_m / 8.0) as f32,
            (length_m / n_slices as f64) as f32,
            ((height_m - cfg.duct_clearance_m) / 8.0) as f32,
        ];
        let body = vec![None; dims[0] * dims[1] * dims[2]];
        let geom = CfdSliceGeometry::from_voxel_grid(&body, dims, cell, cfg);
        (geom, body, dims, cell)
    }

    fn run_duct(
        width_m: f64,
        height_m: f64,
        length_m: f64,
        n_slices: usize,
        cfg: &ChannelCfdConfig,
        q_total_w: f64,
    ) -> ChannelCfdResult {
        let (geom, body, dims, cell) = duct_case(width_m, height_m, length_m, n_slices, cfg);
        let q = vec![q_total_w / n_slices as f64; n_slices];
        evaluate_channel_cfd(&geom, cfg, &q, &body, dims, [0.0; 3], cell, false)
    }

    fn air_cfg(u: f64) -> ChannelCfdConfig {
        ChannelCfdConfig {
            enabled: true,
            fluid: FluidKind::Air,
            axis: CfdFlowAxis::PosY,
            inlet_velocity_m_s: u,
            t_inlet_k: 298.15,
            pressure_pa: 101_325.0,
            duct_clearance_m: 0.002,
        }
    }

    /// `rho, mu` recovered from the reported result only, so the friction check does not
    /// depend on the property library.
    fn rho_mu(r: &ChannelCfdResult) -> (f64, f64) {
        let s = &r.slices[0];
        let rho = r.mass_flow_kg_s / (s.velocity_m_s * s.open_area_m2);
        (
            rho,
            rho * s.velocity_m_s * s.d_hydraulic_m / s.reynolds.max(1e-12),
        )
    }

    #[test]
    fn empty_duct_hydraulic_diameter_equals_four_area_over_wetted_perimeter() {
        // 40 x 20 mm duct: D_h = 2ab/(a+b) = 26.667 mm
        let cfg = air_cfg(1.0);
        let (geom, ..) = duct_case(0.040, 0.020, 0.10, 10, &cfg);
        let exact = 2.0 * 0.040 * 0.020 / (0.040 + 0.020);
        assert!(
            (geom.d_hydraulic_m[4] / exact - 1.0).abs() < 1e-3,
            "D_h = {} m, exact {exact} m",
            geom.d_hydraulic_m[4]
        );
    }

    #[test]
    fn shrouded_fin_channel_hydraulic_diameter_is_that_of_one_channel() {
        // 5 fins (1 cell thick) touching the shroud -> 4 inner channels 3 cells wide, plus 2 edge
        // channels, all bounded by the floor, the shroud and the fins.
        let dims = [25, 4, 10];
        let cell = [0.001_f32, 0.01, 0.001];
        let mut body = vec![None; dims[0] * dims[1] * dims[2]];
        let is_fin = |ix: usize| ix % 5 == 2;
        for iz in 0..dims[2] {
            for iy in 0..dims[1] {
                for ix in (0..dims[0]).filter(|&ix| is_fin(ix)) {
                    body[ix + iy * dims[0] + iz * dims[0] * dims[1]] = Some(0);
                }
            }
        }
        let cfg = ChannelCfdConfig {
            duct_clearance_m: 0.0,
            ..air_cfg(1.0)
        };
        let geom = CfdSliceGeometry::from_voxel_grid(&body, dims, cell, &cfg);
        // open area = 20 columns x 10 mm; perimeter = 4 channels (4 mm wide) + 2 edges (2 mm wide)
        let area = 20e-3 * 10e-3;
        let perim = 4.0 * 2.0 * (4e-3 + 10e-3) + 2.0 * 2.0 * (2e-3 + 10e-3);
        let exact = 4.0 * area / perim;
        assert!((geom.open_area_m2[1] / area - 1.0).abs() < 1e-3);
        assert!(
            (geom.d_hydraulic_m[1] / exact - 1.0).abs() < 1e-3,
            "D_h = {} m, exact {exact} m",
            geom.d_hydraulic_m[1]
        );
    }

    #[test]
    fn microchannel_hydraulic_diameter_is_not_clamped_to_one_millimetre() {
        // 0.4 mm x 0.4 mm water microchannel, D_h = 0.4 mm
        let cfg = ChannelCfdConfig {
            fluid: FluidKind::Water,
            duct_clearance_m: 0.0,
            ..air_cfg(0.5)
        };
        let (geom, ..) = duct_case(0.4e-3, 0.4e-3, 0.02, 10, &cfg);
        assert!(
            (geom.d_hydraulic_m[3] / 0.4e-3 - 1.0).abs() < 1e-3,
            "D_h = {} m",
            geom.d_hydraulic_m[3]
        );
    }

    #[test]
    fn fully_developed_laminar_friction_matches_shah_london_tables() {
        // Shah & London (1978) Table 42: Fanning f*Re for rectangular ducts, L_T boundary.
        // The Hagenbach entrance loss K(inf) (0.67..1.43) is < 0.4 % for this L/(D Re).
        for (alpha, f_re_fanning) in [
            (1.0, 14.227),
            (0.5, 15.548),
            (0.25, 18.233),
            (0.125, 20.585),
        ] {
            let h = 0.010;
            let w = h / alpha;
            let r = run_duct(w, h, 60.0, 60, &air_cfg(0.10), 0.0);
            let (rho, mu) = rho_mu(&r);
            let s = &r.slices[0];
            let re = rho * s.velocity_m_s * s.d_hydraulic_m / mu;
            let exact = 4.0 * f_re_fanning / re
                * (60.0 / s.d_hydraulic_m)
                * 0.5
                * rho
                * s.velocity_m_s
                * s.velocity_m_s;
            let err = r.friction_dp_pa / exact - 1.0;
            assert!(
                err.abs() < 0.015,
                "alpha={alpha}: dp={} Pa, Shah-London {exact} Pa ({:+.1} %)",
                r.friction_dp_pa,
                err * 100.0
            );
        }
    }

    #[test]
    fn developing_laminar_apparent_friction_matches_shah_parallel_plate_correlation() {
        // Shah (1978), parallel plates: f_app Re = 3.44/sqrt(x+)
        //   + (24 + 0.674/(4 x+) - 3.44/sqrt(x+)) / (1 + 2.9e-5 / x+^2)   (Fanning)
        let (w, h) = (0.40, 0.004);
        let l = 0.05;
        let r = run_duct(w, h, l, 50, &air_cfg(2.0), 0.0);
        let (rho, mu) = rho_mu(&r);
        let s = &r.slices[0];
        let (u, d) = (s.velocity_m_s, s.d_hydraulic_m);
        let re = rho * u * d / mu;
        let xp = l / (d * re);
        let a = 3.44 / xp.sqrt();
        let f_app = (a + (24.0 + 0.674 / (4.0 * xp) - a) / (1.0 + 2.9e-5 / (xp * xp))) / re;
        let exact = 4.0 * f_app * (l / d) * 0.5 * rho * u * u;
        let err = r.friction_dp_pa / exact - 1.0;
        assert!(
            err.abs() < 0.03,
            "x+={xp:.4}: dp={} Pa, Shah {exact} Pa ({:+.1} %)",
            r.friction_dp_pa,
            err * 100.0
        );
    }

    #[test]
    fn friction_and_heat_transfer_do_not_depend_on_streamwise_slicing() {
        let coarse = run_duct(0.05, 0.005, 0.10, 8, &air_cfg(1.5), 0.0);
        let fine = run_duct(0.05, 0.005, 0.10, 128, &air_cfg(1.5), 0.0);
        let e_dp = coarse.friction_dp_pa / fine.friction_dp_pa - 1.0;
        let e_h = coarse.mean_h_w_m2_k / fine.mean_h_w_m2_k - 1.0;
        assert!(
            e_dp.abs() < 1e-6,
            "friction differs by {:.2} %",
            e_dp * 100.0
        );
        assert!(e_h.abs() < 1e-6, "mean h differs by {:.2} %", e_h * 100.0);
    }

    #[test]
    fn fully_developed_laminar_nusselt_matches_shah_london_tables() {
        // Shah & London (1978) Table 42: Nu_T, four walls at uniform temperature
        for (alpha, nu_t) in [(1.0, 2.976), (0.5, 3.391), (0.25, 4.439), (0.125, 5.597)] {
            let h = 0.010;
            let r = run_duct(h / alpha, h, 60.0, 60, &air_cfg(0.10), 0.0);
            let nu = r.slices.last().unwrap().nusselt;
            assert!(
                (nu / nu_t - 1.0).abs() < 0.015,
                "alpha={alpha}: Nu={nu}, Shah-London {nu_t}"
            );
        }
    }

    #[test]
    fn mean_nusselt_in_thermal_entrance_matches_stephan_parallel_plate_correlation() {
        // Stephan (1959), simultaneously developing flow between isothermal plates, 0.1<Pr<1000:
        //   Nu_m = 7.55 + 0.024 x*^-1.14 / (1 + 0.0358 Pr^0.17 x*^-0.64)
        let (w, h, l) = (0.60, 0.004, 0.05);
        for u in [0.6, 2.0, 3.5] {
            let r = run_duct(w, h, l, 50, &air_cfg(u), 0.0);
            let s = &r.slices[0];
            let xs = l / (s.d_hydraulic_m * s.reynolds * r.prandtl);
            let nu_ref = 7.55
                + 0.024 * xs.powf(-1.14) / (1.0 + 0.0358 * r.prandtl.powf(0.17) * xs.powf(-0.64));
            let nu = r.slices.iter().map(|s| s.nusselt).sum::<f64>() / r.slices.len() as f64;
            assert!(
                (nu / nu_ref - 1.0).abs() < 0.03,
                "u={u} x*={xs:.4}: Nu_m={nu:.2}, Stephan {nu_ref:.2}"
            );
        }
    }

    #[test]
    fn turbulent_friction_and_nusselt_match_petukhov_gnielinski() {
        // Re ~ 2.5e4 in a square duct, L/D = 100
        let r = run_duct(0.04, 0.04, 4.0, 100, &air_cfg(10.0), 0.0);
        let (rho, mu) = rho_mu(&r);
        let s = r.slices.last().unwrap();
        let re = rho * s.velocity_m_s * s.d_hydraulic_m / mu;
        assert!(re > 1.0e4);
        let f = (0.790 * re.ln() - 1.64).powi(-2);
        let dp = f * (4.0 / s.d_hydraulic_m) * 0.5 * rho * s.velocity_m_s.powi(2);
        let pr = r.prandtl;
        let nu = (f / 8.0) * (re - 1000.0) * pr
            / (1.0 + 12.7 * (f / 8.0).sqrt() * (pr.powf(2.0 / 3.0) - 1.0));
        assert!((r.friction_dp_pa / dp - 1.0).abs() < 0.01);
        assert!((s.nusselt / nu - 1.0).abs() < 0.03, "{} vs {nu}", s.nusselt);
    }

    #[test]
    fn coolant_enthalpy_rise_equals_wall_heat_even_for_large_per_slice_heating() {
        // First law: m_dot * cp * (T_out - T_in) = Q, with m_dot = rho(T_in) * u_in * A.
        let cfg = air_cfg(0.5);
        let (w, h) = (0.04, 0.02);
        let q = 300.0;
        let r = run_duct(w, h, 0.10, 5, &cfg, q);
        let inlet = state_pt(FluidKind::Air, cfg.pressure_pa, cfg.t_inlet_k).unwrap();
        let m_dot = inlet.rho_kg_m3 * cfg.inlet_velocity_m_s * w * h;
        assert!(
            (r.mass_flow_kg_s / m_dot - 1.0).abs() < 1e-4,
            "mass flow {} kg/s, inlet rho*u*A = {m_dot} kg/s",
            r.mass_flow_kg_s
        );
        // cp of air between 298 K and the outlet stays within 1005..1190 J/kg/K
        let cp_eff = q / (r.mass_flow_kg_s * r.delta_t_fluid_k);
        assert!(
            (1000.0..1200.0).contains(&cp_eff),
            "Q/(m dT) = {cp_eff} J/kg/K is not a possible cp of air (dT = {} K)",
            r.delta_t_fluid_k
        );
    }

    #[test]
    fn channel_velocity_satisfies_continuity_in_every_slice() {
        let dims = [10, 6, 10];
        let cell = [0.002_f32, 0.004, 0.002];
        let mut body = vec![None; 600];
        for iz in 0..10 {
            for iy in 2..4 {
                for ix in 0..9 {
                    body[ix + iy * 10 + iz * 60] = Some(0);
                }
            }
        }
        let cfg = ChannelCfdConfig {
            duct_clearance_m: 0.001,
            ..air_cfg(40.0)
        };
        let geom = CfdSliceGeometry::from_voxel_grid(&body, dims, cell, &cfg);
        let r = evaluate_channel_cfd(&geom, &cfg, &[0.0; 6], &body, dims, [0.0; 3], cell, false);
        let flux0 = r.slices[0].velocity_m_s * r.slices[0].open_area_m2;
        for s in &r.slices {
            assert!(
                (s.velocity_m_s * s.open_area_m2 / flux0 - 1.0).abs() < 1e-9,
                "u*A = {} vs {flux0} m3/s",
                s.velocity_m_s * s.open_area_m2
            );
        }
    }

    #[test]
    fn developing_nusselt_matches_muzychka_yovanovich_duct_model_for_all_aspect_ratios() {
        // Muzychka & Yovanovich (J. Heat Transfer 126, 2004), isothermal walls, length average,
        // written on sqrt(A); published accuracy +-15 %.
        let my = |x_star: f64, pr: f64, eps: f64| -> f64 {
            let pi = std::f64::consts::PI;
            let d_over_l = 2.0 * eps / (1.0 + eps) / eps.sqrt();
            let z = x_star * d_over_l * d_over_l;
            let m = 2.27 + 1.65 * pr.cbrt();
            let f_pr = 0.564 / (1.0 + (1.664 * pr.powf(1.0 / 6.0)).powf(4.5)).powf(2.0 / 9.0);
            let f_re = 12.0
                / (eps.sqrt()
                    * (1.0 + eps)
                    * (1.0 - 192.0 * eps / pi.powi(5) * (pi / (2.0 * eps)).tanh()));
            let entry = 2.0 * f_pr / z.sqrt();
            let leveque = (1.5 * 0.409 * (f_re / z).cbrt()).powi(5);
            let fd = (3.24 * (f_re / (8.0 * pi.sqrt() * eps.powf(0.1)))).powi(5);
            (entry.powf(m) + (leveque + fd).powf(m / 5.0)).powf(1.0 / m) * d_over_l
        };
        for fluid in [FluidKind::Air, FluidKind::Water] {
            for alpha in [1.0_f64, 0.5, 0.2, 0.05] {
                for l_over_d in [5.0, 20.0, 80.0] {
                    let h = 0.004_f64;
                    let d = 2.0 * h / (1.0 + alpha);
                    let nu_visc: f64 = if fluid == FluidKind::Air {
                        1.6e-5
                    } else {
                        0.9e-6
                    };
                    let cfg = ChannelCfdConfig {
                        fluid,
                        ..air_cfg((800.0 * nu_visc / d).max(0.05))
                    };
                    let l = l_over_d * d;
                    let r = run_duct(h / alpha, h, l, 40, &cfg, 0.0);
                    let s = &r.slices[0];
                    let xs = l / (s.d_hydraulic_m * s.reynolds * r.prandtl);
                    let nu = r.slices.iter().map(|s| s.nusselt).sum::<f64>() / 40.0;
                    let nu_ref = my(xs, r.prandtl, alpha);
                    assert!(
                        (nu / nu_ref - 1.0).abs() < 0.12,
                        "{fluid:?} alpha={alpha} x*={xs:.4}: Nu_m={nu:.2}, M&Y {nu_ref:.2}"
                    );
                }
            }
        }
    }

    #[test]
    fn liquid_heated_past_saturation_keeps_liquid_velocity_and_is_flagged() {
        let cfg = ChannelCfdConfig {
            fluid: FluidKind::Water,
            ..air_cfg(0.05)
        };
        // 1 atm water at 25 C would need > 100 K of sensible heating
        let r = run_duct(0.02, 0.02, 0.10, 10, &cfg, 15_000.0);
        assert!(
            r.max_velocity_m_s < 0.06,
            "liquid water velocity jumped to {} m/s",
            r.max_velocity_m_s
        );
        assert!(r.regime_en.contains("boiling not modelled"));
    }
}
