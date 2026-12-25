//! Finite-volume discretisation behind [`crate::solver3d`].
//!
//! - Cell faces coincide with body faces ([`StretchedGrid3D::for_scene`]), so thin layers and fins
//!   keep their true thickness and area. Curved and imported bodies are voxelised on that grid and
//!   corrected per body so that volume, cross-section and wetted area match the real geometry.
//! - There is exactly one definition of the heat flow through a face ([`ThermalFvm::link`] between
//!   cells, [`ThermalFvm::surface`] to the outside). Assembly, CFD coupling, energy audit and
//!   post-processing all use it, so they cannot disagree.
//! - Steady problems use Newton iterations on the `T^4` surface balance with Picard updates of
//!   `k(T)`; transients advance enthalpy with the second-order L-stable SDIRK2 scheme, which
//!   conserves latent heat for any step size.

use std::sync::atomic::{AtomicBool, Ordering};

use glam::DVec3;
use rayon::prelude::*;

use crate::materials::SolidMaterial;
use crate::mesh3d::{FaceBoundaryKind, FaceSide, ThermalScene3D, TriMesh, VolumeShape};
use crate::multigrid::{solve_amg_pcg, AmgPreconditioner, CsrView};
use crate::solver3d::STEFAN_BOLTZMANN;
use crate::solver_accel::{StretchedAxis, StretchedGrid3D};

/// Marks "no cell" / "no neighbour".
pub(crate) const NONE: u32 = u32::MAX;
const CHUNK: usize = 2_048;
/// Temperatures are kept inside this range when evaluating material and radiation laws.
const T_RANGE: (f64, f64) = (40.0, 4000.0);

/// Axis and direction of each of the six cell sides, in [`side_index`] order.
pub(crate) const SIDES: [(usize, bool); 6] = [
    (0, false),
    (0, true),
    (1, false),
    (1, true),
    (2, false),
    (2, true),
];

pub(crate) fn side_index(side: FaceSide) -> usize {
    match side {
        FaceSide::NegX => 0,
        FaceSide::PosX => 1,
        FaceSide::NegY => 2,
        FaceSide::PosY => 3,
        FaceSide::NegZ => 4,
        FaceSide::PosZ => 5,
    }
}

/// Grid axis in double precision.
#[derive(Clone, Debug)]
pub(crate) struct Axis {
    pub faces: Vec<f64>,
    pub centers: Vec<f64>,
    pub widths: Vec<f64>,
}

impl Axis {
    fn new(a: &StretchedAxis) -> Self {
        let faces: Vec<f64> = a.faces.iter().map(|&f| f as f64).collect();
        Self {
            centers: faces.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect(),
            widths: faces.windows(2).map(|w| w[1] - w[0]).collect(),
            faces,
        }
    }

    pub fn len(&self) -> usize {
        self.widths.len()
    }

    /// Index of the cell containing `x`, clamped to the grid.
    pub fn locate(&self, x: f64) -> usize {
        self.faces
            .partition_point(|&f| f <= x)
            .saturating_sub(1)
            .min(self.len() - 1)
    }

    /// Neighbouring cell centres around `x` and the weight of the upper one.
    fn bracket(&self, x: f64) -> (usize, usize, f64) {
        let n = self.len();
        let hi = self.centers.partition_point(|&c| c <= x);
        if hi == 0 {
            (0, 0, 0.0)
        } else if hi == n {
            (n - 1, n - 1, 0.0)
        } else {
            let (a, b) = (self.centers[hi - 1], self.centers[hi]);
            (hi - 1, hi, (x - a) / (b - a))
        }
    }

    /// Cells whose centre lies in `[a, b]`; the cell containing the midpoint if there is none.
    fn cover(&self, a: f64, b: f64) -> std::ops::Range<usize> {
        let tol = 1e-9 * (self.faces[self.len()] - self.faces[0]);
        let start = self.centers.partition_point(|&c| c < a - tol);
        let end = self.centers.partition_point(|&c| c <= b + tol);
        if start < end {
            start..end
        } else {
            let i = self.locate(0.5 * (a + b));
            i..i + 1
        }
    }
}

/// Volume, projected cross-section and wetted area of a body, exact or as voxelised.
#[derive(Clone, Copy, Debug, Default)]
struct BodyMetrics {
    volume: f64,
    /// Half the area projected along each axis: the cross-section of a convex body.
    section: [f64; 3],
    /// Wetted area per side. Sloped surfaces are split as `n_a^2 dA`, which sums to the true area.
    wetted: [f64; 6],
    /// Whether the volume is meaningful (closed surface).
    closed: bool,
}

/// Volume of a body [m^3]: exact for analytic shapes, from the closed surface for meshes.
pub(crate) fn body_volume_m3(body: &crate::mesh3d::BodyPart) -> f64 {
    BodyMetrics::exact(&body.shape, &body.mesh).volume
}

impl BodyMetrics {
    fn exact(shape: &VolumeShape, mesh: &TriMesh) -> Self {
        match *shape {
            VolumeShape::Box { min, max } => {
                let l: [f64; 3] = std::array::from_fn(|a| (max[a] as f64 - min[a] as f64).abs());
                let s = [l[1] * l[2], l[0] * l[2], l[0] * l[1]];
                Self {
                    volume: l[0] * l[1] * l[2],
                    section: s,
                    wetted: [s[0], s[0], s[1], s[1], s[2], s[2]],
                    closed: true,
                }
            }
            VolumeShape::CylinderZ {
                z0,
                z1,
                r_inner,
                r_outer,
                ..
            } => {
                let (ri, ro) = (r_inner.max(0.0) as f64, r_outer as f64);
                let h = (z1 as f64 - z0 as f64).abs();
                let disc = std::f64::consts::PI * (ro * ro - ri * ri);
                let wall = std::f64::consts::PI * (ro + ri) * h * 0.5;
                Self {
                    volume: disc * h,
                    section: [2.0 * (ro + ri) * h, 2.0 * (ro + ri) * h, disc],
                    wetted: [wall, wall, wall, wall, disc, disc],
                    closed: true,
                }
            }
            VolumeShape::CustomMesh => Self::from_mesh(mesh),
        }
    }

    fn from_mesh(mesh: &TriMesh) -> Self {
        let mut m = Self::default();
        let mut vector_area = DVec3::ZERO;
        let mut area = 0.0;
        let origin = mesh.positions.first().map_or(DVec3::ZERO, |p| point(*p));
        for tri in triangles(mesh) {
            let [a, b, c] = tri.map(|p| p - origin);
            let s = 0.5 * (b - a).cross(c - a);
            let len = s.length();
            if len <= 0.0 {
                continue;
            }
            m.volume += a.dot(b.cross(c)) / 6.0;
            vector_area += s;
            area += len;
            for (k, v) in s.to_array().into_iter().enumerate() {
                m.section[k] += 0.5 * v.abs();
                m.wetted[2 * k + usize::from(v > 0.0)] += v * v / len;
            }
        }
        m.closed = area > 0.0 && vector_area.length() < 1e-3 * area && m.volume.abs() > 0.0;
        if !m.closed || m.volume < 0.0 {
            // Orientation is unknown or inverted: only the sum of opposite sides is reliable.
            for k in 0..3 {
                let mean = 0.5 * (m.wetted[2 * k] + m.wetted[2 * k + 1]);
                m.wetted[2 * k] = mean;
                m.wetted[2 * k + 1] = mean;
            }
        }
        m.volume = m.volume.abs();
        m
    }
}

/// Multipliers that make a voxelised body behave like the real one.
#[derive(Clone, Copy, Debug)]
struct BodyScale {
    conductivity: [f64; 3],
    area: [f64; 6],
    volume: f64,
}

impl BodyScale {
    const UNIT: Self = Self {
        conductivity: [1.0; 3],
        area: [1.0; 6],
        volume: 1.0,
    };

    fn new(real: &BodyMetrics, voxel: &BodyMetrics) -> Self {
        let ratio = |a: f64, b: f64| {
            if a > 0.0 && b > 0.0 {
                a / b
            } else {
                1.0
            }
        };
        let mut s = Self::UNIT;
        s.area = std::array::from_fn(|d| ratio(real.wetted[d], voxel.wetted[d]).clamp(0.2, 5.0));
        if real.closed {
            s.volume = ratio(real.volume, voxel.volume).clamp(1e-3, 1e3);
            // Along each axis: resistance ~ length / section and length = volume / section.
            s.conductivity = std::array::from_fn(|a| {
                let section = ratio(real.section[a], voxel.section[a]);
                (section * section / s.volume).clamp(1e-3, 1e3)
            });
        }
        s
    }
}

fn point(p: [f32; 3]) -> DVec3 {
    DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64)
}

fn triangles(mesh: &TriMesh) -> impl Iterator<Item = [DVec3; 3]> + '_ {
    mesh.indices.iter().filter_map(|tri| {
        let mut out = [DVec3::ZERO; 3];
        for (o, &i) in out.iter_mut().zip(tri) {
            *o = point(*mesh.positions.get(i as usize)?);
        }
        Some(out)
    })
}

/// Heat exchange of one exposed cell side, linearised about the current cell temperature:
/// heat leaving the cell is `g (T - t_eff) - imposed`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SurfaceFlow {
    g: f64,
    t_eff: f64,
    /// Heat pushed in by a prescribed-flux condition [W].
    imposed: f64,
    /// Heat leaving by convection, radiation, and into a fixed-temperature face [W].
    convection: f64,
    radiation: f64,
    fixed: f64,
}

impl SurfaceFlow {
    /// Net heat leaving the cell at the linearisation point [W].
    pub fn outflow(&self) -> f64 {
        self.convection + self.radiation + self.fixed - self.imposed
    }
}

/// Global heat rates [W]; the `*_out` members are positive when heat leaves the free cells.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct HeatRates {
    pub source: f64,
    pub convection_out: f64,
    pub radiation_out: f64,
    pub fixed_in: f64,
    pub fixed_out: f64,
}

impl HeatRates {
    pub fn net_in(&self) -> f64 {
        self.source + self.fixed_in - self.fixed_out - self.convection_out - self.radiation_out
    }

    /// Largest one-way heat flow: the reference for relative balance errors.
    pub fn throughput(&self) -> f64 {
        (self.source.max(0.0) + self.fixed_in)
            .max(self.fixed_out + self.convection_out.max(0.0) + self.radiation_out.max(0.0))
    }

    fn add_scaled(&mut self, o: &Self, w: f64) {
        self.source += w * o.source;
        self.convection_out += w * o.convection_out;
        self.radiation_out += w * o.radiation_out;
        self.fixed_in += w * o.fixed_in;
        self.fixed_out += w * o.fixed_out;
    }

    pub fn merged(mut self, o: Self) -> Self {
        self.add_scaled(&o, 1.0);
        self
    }
}

/// Per-slice convection state supplied by the channel-flow model.
#[derive(Clone, Copy)]
pub(crate) struct FlowSlices<'a> {
    pub h: &'a [f64],
    pub t: &'a [f64],
}

/// Convergence record of the linear and nonlinear iterations.
#[derive(Clone, Debug, Default)]
pub(crate) struct SolveStats {
    pub linear_iterations: usize,
    pub nonlinear_iterations: usize,
    pub final_residual: f64,
    pub residual_history: Vec<f64>,
    pub converged: bool,
}

pub(crate) struct ThermalFvm<'a> {
    scene: &'a ThermalScene3D,
    pub materials: Vec<SolidMaterial>,
    pub axes: [Axis; 3],
    pub dims: [usize; 3],
    /// Active cell index per grid cell, or [`NONE`] in air.
    pub active_of_cell: Vec<u32>,
    /// Grid cell of each active cell. Unknowns come first, cells of fixed-temperature bodies last.
    pub cell_of_active: Vec<u32>,
    pub body_of_active: Vec<u32>,
    /// Number of unknown temperatures.
    pub n_free: usize,
    neighbours: Vec<[u32; 6]>,
    /// Half thickness over the conductivity multiplier, per active cell and axis: dividing by the
    /// in-plane conductivity gives the centre-to-side resistance [m^2 K/W].
    half_length: Vec<[f64; 3]>,
    /// Side area per active cell and axis [m^2].
    areas: Vec<[f64; 3]>,
    scales: Vec<BodyScale>,
    contact_r: Vec<f64>,
    face_bcs: Vec<[Option<FaceBoundaryKind>; 6]>,
    /// Full-load heat source per unknown [W] together with the body that sets its load profile.
    sources: Vec<(u32, u32, f64)>,
    /// Flow slice per active cell (empty without CFD coupling).
    pub slice_of_active: Vec<u32>,
    row_ptr: Vec<usize>,
    col_idx: Vec<u32>,
    /// Unknowns pinned to the initial temperature: adiabatic islands without any heat load.
    pinned: Vec<u32>,
    /// Bodies too thin or small to own a cell; their heat goes into the nearest cell.
    pub unresolved_bodies: Vec<usize>,
}

impl<'a> ThermalFvm<'a> {
    pub fn new(scene: &'a ThermalScene3D, steady: bool) -> anyhow::Result<Self> {
        validate(scene)?;
        let grid = StretchedGrid3D::for_scene(scene);
        let axes = [Axis::new(&grid.x), Axis::new(&grid.y), Axis::new(&grid.z)];
        let dims: [usize; 3] = std::array::from_fn(|a| axes[a].len());
        let n_cells = dims[0] * dims[1] * dims[2];
        let n_bodies = scene.bodies.len();
        let materials: Vec<SolidMaterial> = scene
            .bodies
            .iter()
            .map(|b| b.effective_material())
            .collect();

        // Later bodies win where bodies overlap.
        let mut cell_body = vec![NONE; n_cells];
        let mut scales = Vec::with_capacity(n_bodies);
        let mut stamp = vec![NONE; n_cells];
        for (bi, body) in scene.bodies.iter().enumerate() {
            let cells = voxelize(&body.shape, &body.mesh, &axes, dims);
            for &c in &cells {
                stamp[c as usize] = bi as u32;
                cell_body[c as usize] = bi as u32;
            }
            let voxel = voxel_metrics(&cells, &stamp, bi as u32, &axes, dims);
            scales.push(BodyScale::new(
                &BodyMetrics::exact(&body.shape, &body.mesh),
                &voxel,
            ));
        }

        // Unknowns first, prescribed cells last.
        let is_fixed = |b: u32| scene.bodies[b as usize].fixed_temperature_k.is_some();
        let solid = |fixed: bool| {
            cell_body
                .iter()
                .enumerate()
                .filter(move |(_, &b)| b != NONE && is_fixed(b) == fixed)
                .map(|(c, _)| c as u32)
        };
        let mut cell_of_active: Vec<u32> = solid(false).collect();
        let n_free = cell_of_active.len();
        cell_of_active.extend(solid(true));
        if cell_of_active.is_empty() {
            anyhow::bail!("유효한 고체 격자(DOF)를 생성하지 못했습니다");
        }
        let mut active_of_cell = vec![NONE; n_cells];
        for (i, &c) in cell_of_active.iter().enumerate() {
            active_of_cell[c as usize] = i as u32;
        }
        let body_of_active: Vec<u32> = cell_of_active
            .iter()
            .map(|&c| cell_body[c as usize])
            .collect();
        let neighbours: Vec<[u32; 6]> = cell_of_active
            .par_iter()
            .map(|&c| {
                let ijk = unravel(c as usize, dims);
                std::array::from_fn(|s| {
                    step(ijk, s, dims).map_or(NONE, |q| active_of_cell[ravel(q, dims)])
                })
            })
            .collect();

        let mut row_ptr = Vec::with_capacity(n_free + 1);
        let mut col_idx = Vec::with_capacity(n_free * 7);
        row_ptr.push(0);
        for (i, nb) in neighbours[..n_free].iter().enumerate() {
            col_idx.extend(nb.iter().filter(|&&q| (q as usize) < n_free));
            col_idx.push(i as u32);
            row_ptr.push(col_idx.len());
        }

        let mut fvm = Self {
            scene,
            materials,
            axes,
            dims,
            active_of_cell,
            cell_of_active,
            body_of_active,
            n_free,
            neighbours,
            half_length: Vec::new(),
            areas: Vec::new(),
            scales,
            contact_r: contact_table(scene),
            face_bcs: face_bc_table(scene),
            sources: Vec::new(),
            slice_of_active: Vec::new(),
            row_ptr,
            col_idx,
            pinned: Vec::new(),
            unresolved_bodies: Vec::new(),
        };
        fvm.areas = (0..fvm.n_active())
            .map(|i| {
                let d = fvm.widths(i);
                [d[1] * d[2], d[0] * d[2], d[0] * d[1]]
            })
            .collect();
        fvm.half_length = (0..fvm.n_active())
            .map(|i| {
                let d = fvm.widths(i);
                std::array::from_fn(|a| 0.5 * d[a] / fvm.conductivity_factor(i, a))
            })
            .collect();
        fvm.distribute_sources();
        if steady {
            fvm.check_heat_sinks()?;
        }
        Ok(fvm)
    }

    pub fn n_active(&self) -> usize {
        self.cell_of_active.len()
    }

    pub fn ijk(&self, i: usize) -> [usize; 3] {
        unravel(self.cell_of_active[i] as usize, self.dims)
    }

    pub fn center(&self, i: usize) -> DVec3 {
        let c = self.ijk(i);
        DVec3::from_array(std::array::from_fn(|a| self.axes[a].centers[c[a]]))
    }

    fn widths(&self, i: usize) -> [f64; 3] {
        let c = self.ijk(i);
        std::array::from_fn(|a| self.axes[a].widths[c[a]])
    }

    /// Geometric cell volume [m^3].
    pub fn cell_volume(&self, i: usize) -> f64 {
        self.widths(i).iter().product()
    }

    /// Mass of the material represented by a cell [kg].
    pub fn cell_mass(&self, i: usize) -> f64 {
        let b = self.body_of_active[i] as usize;
        self.materials[b].rho_kg_m3 * self.scales[b].volume * self.cell_volume(i)
    }

    /// Spreads each body's heat over its cells so that the total is always exactly `heat_power_w`.
    fn distribute_sources(&mut self) {
        let n_bodies = self.scene.bodies.len();
        let mut volume = vec![0.0; n_bodies];
        for i in 0..self.n_active() {
            volume[self.body_of_active[i] as usize] += self.cell_volume(i);
        }
        let mut sources = Vec::new();
        for i in 0..self.n_free {
            let b = self.body_of_active[i] as usize;
            let q = self.scene.bodies[b].heat_power_w;
            if q != 0.0 {
                sources.push((i as u32, b as u32, q * self.cell_volume(i) / volume[b]));
            }
        }
        for (b, body) in self.scene.bodies.iter().enumerate() {
            if volume[b] > 0.0 {
                continue;
            }
            self.unresolved_bodies.push(b);
            if body.heat_power_w != 0.0 && body.fixed_temperature_k.is_none() {
                let (mn, mx) = body.mesh.bounds();
                let mid = 0.5 * (point(mn) + point(mx));
                let nearest = (0..self.n_free).min_by(|&p, &q| {
                    let d = |i: usize| self.center(i).distance_squared(mid);
                    d(p).total_cmp(&d(q))
                });
                if let Some(i) = nearest {
                    sources.push((i as u32, b as u32, body.heat_power_w));
                }
            }
        }
        self.sources = sources;
    }

    /// A steady solution needs a heat sink for every connected group of cells that receives heat.
    fn check_heat_sinks(&mut self) -> anyhow::Result<()> {
        let mut inflow = vec![0.0; self.n_free];
        for &(i, _, q) in &self.sources {
            inflow[i as usize] += q;
        }
        let mut seen = vec![false; self.n_free];
        let mut stack = Vec::new();
        for start in 0..self.n_free {
            if seen[start] {
                continue;
            }
            seen[start] = true;
            stack.push(start);
            let (mut has_sink, mut net, mut gross) = (false, 0.0, 0.0);
            while let Some(i) = stack.pop() {
                net += inflow[i];
                gross += inflow[i].abs();
                for s in 0..6 {
                    let q = self.neighbours[i][s] as usize;
                    if q < self.n_free {
                        if !seen[q] {
                            seen[q] = true;
                            stack.push(q);
                        }
                    } else if q != NONE as usize {
                        has_sink = true;
                    } else {
                        match self.boundary_kind(i, s, None) {
                            FaceBoundaryKind::Adiabatic => {}
                            FaceBoundaryKind::HeatFlux { q_w_m2 } => {
                                let w = q_w_m2 * self.surface_area(i, s);
                                net += w;
                                gross += w.abs();
                            }
                            _ => has_sink = true,
                        }
                    }
                }
            }
            if !has_sink {
                if net.abs() > 1e-9 + 1e-9 * gross {
                    anyhow::bail!(
                        "정상상태 해가 존재하지 않습니다: '{}' 부품에 {:.3} W가 유입되지만 열이 빠져나갈 면이 없습니다 (모든 면 단열). 대류/고정온도 경계를 추가하거나 과도해석을 사용하세요. / No steady state: heat enters but every exposed face is adiabatic.",
                        self.scene.bodies[self.body_of_active[start] as usize].name,
                        net
                    );
                }
                self.pinned.push(start as u32);
            }
        }
        Ok(())
    }

    /// Boundary condition of an exposed cell side.
    fn boundary_kind(
        &self,
        i: usize,
        side: usize,
        flow: Option<FlowSlices<'_>>,
    ) -> FaceBoundaryKind {
        let b = self.body_of_active[i] as usize;
        if let Some(bc) = self.face_bcs[b][side] {
            return bc;
        }
        if self.scene.insulate_bottom && side == 4 && self.ijk(i)[2] == 0 {
            return FaceBoundaryKind::Adiabatic;
        }
        match flow {
            Some(f) => {
                let s = self.slice_of_active[i] as usize;
                FaceBoundaryKind::Convection {
                    h_w_m2_k: f.h[s],
                    t_amb_k: f.t[s],
                }
            }
            None => FaceBoundaryKind::Convection {
                h_w_m2_k: self.scene.h_conv_w_m2_k,
                t_amb_k: self.scene.t_ambient_k,
            },
        }
    }

    /// Cross-section of a cell side as gridded [m^2].
    #[inline]
    fn side_area(&self, i: usize, side: usize) -> f64 {
        self.areas[i][SIDES[side].0]
    }

    /// Real wetted area represented by an exposed cell side [m^2].
    fn surface_area(&self, i: usize, side: usize) -> f64 {
        self.side_area(i, side) * self.scales[self.body_of_active[i] as usize].area[side]
    }

    /// Effective conductivity along an axis divided by the in-plane material conductivity.
    fn conductivity_factor(&self, i: usize, axis: usize) -> f64 {
        let b = self.body_of_active[i] as usize;
        let anisotropy = if axis == 2 {
            self.materials[b].anisotropy_z_ratio.clamp(0.002, 100.0)
        } else {
            1.0
        };
        anisotropy * self.scales[b].conductivity[axis]
    }

    /// Resistance from the cell centre to its side, per unit gridded area [m^2 K/W].
    #[inline]
    fn half_resistance(&self, i: usize, axis: usize, k_xy: f64) -> f64 {
        self.half_length[i][axis] / k_xy
    }

    /// Conductance between cell `i` and its neighbour `q` across `side` [W/K].
    fn link(&self, i: usize, q: usize, side: usize, k: &[f64]) -> f64 {
        let axis = SIDES[side].0;
        let (bi, bq) = (
            self.body_of_active[i] as usize,
            self.body_of_active[q] as usize,
        );
        let mut r = self.half_resistance(i, axis, k[i]) + self.half_resistance(q, axis, k[q]);
        if bi != bq {
            // A staircase interface is longer than the real one; keep the real contact area.
            let area = self.scales[bi].area[side].min(self.scales[bq].area[side ^ 1]);
            r += self.contact_r[bi * self.scene.bodies.len() + bq] / area;
        }
        self.side_area(i, side) / r.max(1e-12)
    }

    /// Heat exchange of an exposed side at cell temperature `t`.
    fn surface(
        &self,
        i: usize,
        side: usize,
        t: f64,
        k_xy: f64,
        flow: Option<FlowSlices<'_>>,
    ) -> SurfaceFlow {
        let grid_area = self.side_area(i, side);
        let r_half = self.half_resistance(i, SIDES[side].0, k_xy) / grid_area;
        match self.boundary_kind(i, side, flow) {
            FaceBoundaryKind::Adiabatic => SurfaceFlow::default(),
            FaceBoundaryKind::HeatFlux { q_w_m2 } => SurfaceFlow {
                imposed: q_w_m2 * self.surface_area(i, side),
                ..Default::default()
            },
            FaceBoundaryKind::FixedTemp { t_k } => {
                let t_fix = t_k.clamp(T_RANGE.0, T_RANGE.1);
                let g = 1.0 / r_half.max(1e-12);
                SurfaceFlow {
                    g,
                    t_eff: t_fix,
                    fixed: g * (t - t_fix),
                    ..Default::default()
                }
            }
            FaceBoundaryKind::Convection { h_w_m2_k, t_amb_k } => {
                let area = self.surface_area(i, side);
                let ha = h_w_m2_k.max(0.05) * area;
                let t_fluid = t_amb_k.max(50.0);
                let body = self.body_of_active[i] as usize;
                let sigma_a = if self.scene.enable_radiation {
                    self.materials[body].emissivity.clamp(0.0, 1.0) * STEFAN_BOLTZMANN * area
                } else {
                    0.0
                };
                let t_env4 = self.scene.t_ambient_k.max(50.0).powi(4);
                // Surface temperature from (t - ts)/r_half = ha (ts - t_fluid) + sigma_a (ts^4 - env^4).
                // The residual is concave and decreasing in ts, so Newton converges from any start.
                let mut ts = (t + r_half * ha * t_fluid) / (1.0 + r_half * ha);
                if sigma_a > 0.0 {
                    ts = ts.max(t);
                    for _ in 0..30 {
                        let ts3 = ts * ts * ts;
                        let f = (t - ts)
                            - r_half * (ha * (ts - t_fluid) + sigma_a * (ts3 * ts - t_env4));
                        let slope = 1.0 + r_half * (ha + 4.0 * sigma_a * ts3);
                        let dts = f / slope;
                        ts = (ts + dts).max(1.0);
                        if dts.abs() < 1e-10 * ts {
                            break;
                        }
                    }
                }
                let convection = ha * (ts - t_fluid);
                let radiation = sigma_a * (ts.powi(4) - t_env4);
                let g = 1.0 / (r_half + 1.0 / (ha + 4.0 * sigma_a * ts.powi(3)));
                SurfaceFlow {
                    g,
                    t_eff: t - (convection + radiation) / g,
                    convection,
                    radiation,
                    ..Default::default()
                }
            }
        }
    }

    pub fn initial_temperatures(&self) -> Vec<f64> {
        let t0 = self.scene.initial_temperature_k.max(50.0);
        self.body_of_active
            .iter()
            .map(|&b| {
                self.scene.bodies[b as usize]
                    .fixed_temperature_k
                    .unwrap_or(t0)
            })
            .collect()
    }

    /// In-plane conductivity of every active cell.
    fn conductivities(&self, t: &[f64]) -> Vec<f64> {
        (0..self.n_active())
            .into_par_iter()
            .with_min_len(CHUNK)
            .map(|i| {
                self.materials[self.body_of_active[i] as usize]
                    .conductivity_at(t[i].clamp(T_RANGE.0, T_RANGE.1))
            })
            .collect()
    }

    fn source_vector(&self, load: &[f64]) -> Vec<f64> {
        let mut q = vec![0.0; self.n_free];
        for &(i, b, w) in &self.sources {
            q[i as usize] += w * load[b as usize];
        }
        q
    }

    /// Assembles the linearised system about `t`. `storage` adds a diagonal and right-hand-side
    /// term per unknown (transient enthalpy).
    fn assemble(
        &self,
        t: &[f64],
        source: &[f64],
        flow: Option<FlowSlices<'_>>,
        storage: Option<(&[f64], &[f64])>,
        values: &mut Vec<f64>,
        rhs: &mut Vec<f64>,
    ) {
        let k = self.conductivities(t);
        values.resize(self.col_idx.len(), 0.0);
        rhs.resize(self.n_free, 0.0);
        let mut tasks = Vec::with_capacity(self.n_free / CHUNK + 1);
        let (mut v_rest, mut b_rest) = (values.as_mut_slice(), rhs.as_mut_slice());
        let mut start = 0;
        while start < self.n_free {
            let end = (start + CHUNK).min(self.n_free);
            let (v, v_next) = v_rest.split_at_mut(self.row_ptr[end] - self.row_ptr[start]);
            let (b, b_next) = b_rest.split_at_mut(end - start);
            tasks.push((start, v, b));
            (v_rest, b_rest, start) = (v_next, b_next, end);
        }
        tasks.into_par_iter().for_each(|(start, vals, b)| {
            let base = self.row_ptr[start];
            for (off, b_i) in b.iter_mut().enumerate() {
                let i = start + off;
                let mut p = self.row_ptr[i] - base;
                let (mut diag, mut acc) = (0.0, source[i]);
                for (side, &q) in self.neighbours[i].iter().enumerate() {
                    if q == NONE {
                        let s = self.surface(i, side, t[i], k[i], flow);
                        diag += s.g;
                        acc += s.g * s.t_eff + s.imposed;
                        continue;
                    }
                    let q = q as usize;
                    let g = self.link(i, q, side, &k);
                    diag += g;
                    if q < self.n_free {
                        vals[p] = -g;
                        p += 1;
                    } else {
                        acc += g * t[q];
                    }
                }
                if let Some((d, r)) = storage {
                    diag += d[i];
                    acc += r[i];
                }
                vals[p] = diag;
                *b_i = acc;
            }
        });
        if storage.is_none() {
            for &i in &self.pinned {
                let i = i as usize;
                let p = self.row_ptr[i + 1] - 1;
                let g = values[p].max(1e-9);
                values[p] += g;
                rhs[i] += g * self.scene.initial_temperature_k.max(50.0);
            }
        }
    }

    fn view<'b>(&'b self, values: &'b [f64]) -> CsrView<'b> {
        CsrView {
            row_ptr: &self.row_ptr,
            col_idx: &self.col_idx,
            values,
        }
    }

    /// Output voxels of the uniform display grid: the active cell shown in each, or [`NONE`].
    pub fn display_cells(&self, lo: [f32; 3], size: [f32; 3], dims: [usize; 3]) -> Vec<u32> {
        // Solver cells overlapped by each output voxel along each axis, and the one at its centre.
        let along: [Vec<(usize, usize, usize)>; 3] = std::array::from_fn(|a| {
            (0..dims[a])
                .map(|i| {
                    let x0 = lo[a] as f64 + i as f64 * size[a] as f64;
                    let d = size[a] as f64;
                    (
                        self.axes[a].locate(x0 + 1e-6 * d),
                        self.axes[a].locate(x0 + 0.5 * d),
                        self.axes[a].locate(x0 + (1.0 - 1e-6) * d),
                    )
                })
                .collect()
        });
        // Only bodies thinner than a voxel may claim it without covering its centre; otherwise fins
        // and films would disappear from exports, or thick bodies would grow.
        let thin: Vec<bool> = self
            .scene
            .bodies
            .iter()
            .map(|b| {
                let (mn, mx) = b.mesh.bounds();
                (0..3).any(|a| mx[a] - mn[a] < size[a])
            })
            .collect();
        (0..dims[0] * dims[1] * dims[2])
            .into_par_iter()
            .with_min_len(CHUNK)
            .map(|g| {
                let c = unravel(g, dims);
                let r: [(usize, usize, usize); 3] = std::array::from_fn(|a| along[a][c[a]]);
                let mid = self.active_of_cell[ravel([r[0].1, r[1].1, r[2].1], self.dims)];
                if mid != NONE {
                    return mid;
                }
                for k in r[2].0..=r[2].2 {
                    for j in r[1].0..=r[1].2 {
                        for i in r[0].0..=r[0].2 {
                            let a = self.active_of_cell[ravel([i, j, k], self.dims)];
                            if a != NONE && thin[self.body_of_active[a as usize] as usize] {
                                return a;
                            }
                        }
                    }
                }
                NONE
            })
            .collect()
    }

    /// Global heat balance of the unknown cells at temperature field `t`.
    pub fn heat_rates(&self, t: &[f64], load: &[f64], flow: Option<FlowSlices<'_>>) -> HeatRates {
        let k = self.conductivities(t);
        let mut rates = (0..self.n_free)
            .into_par_iter()
            .with_min_len(CHUNK)
            .fold(HeatRates::default, |mut acc, i| {
                for (side, &q) in self.neighbours[i].iter().enumerate() {
                    let fixed = if q == NONE {
                        let s = self.surface(i, side, t[i], k[i], flow);
                        acc.source += s.imposed;
                        acc.convection_out += s.convection;
                        acc.radiation_out += s.radiation;
                        s.fixed
                    } else if q as usize >= self.n_free {
                        self.link(i, q as usize, side, &k) * (t[i] - t[q as usize])
                    } else {
                        continue;
                    };
                    if fixed > 0.0 {
                        acc.fixed_out += fixed;
                    } else {
                        acc.fixed_in -= fixed;
                    }
                }
                acc
            })
            .reduce(HeatRates::default, HeatRates::merged);
        rates.source += self
            .sources
            .iter()
            .map(|&(_, b, q)| q * load[b as usize])
            .sum::<f64>();
        rates
    }

    /// Convective heat [W] given to each flow slice.
    pub fn slice_heat(&self, t: &[f64], flow: FlowSlices<'_>) -> Vec<f64> {
        let k = self.conductivities(t);
        let mut q = vec![0.0; flow.h.len()];
        for i in 0..self.n_active() {
            for (side, &nb) in self.neighbours[i].iter().enumerate() {
                if nb == NONE {
                    q[self.slice_of_active[i] as usize] +=
                        self.surface(i, side, t[i], k[i], Some(flow)).convection;
                }
            }
        }
        q
    }

    /// Heat flux through the six sides of every active cell, positive along the axis [W/m^2].
    pub fn side_fluxes(&self, t: &[f64], flow: Option<FlowSlices<'_>>) -> Vec<[f64; 6]> {
        let k = self.conductivities(t);
        (0..self.n_active())
            .into_par_iter()
            .with_min_len(CHUNK)
            .map(|i| {
                std::array::from_fn(|side| {
                    let q = self.neighbours[i][side];
                    let out = if q == NONE {
                        self.surface(i, side, t[i], k[i], flow).outflow()
                    } else {
                        self.link(i, q as usize, side, &k) * (t[i] - t[q as usize])
                    };
                    let sign = if SIDES[side].1 { 1.0 } else { -1.0 };
                    sign * out / self.side_area(i, side)
                })
            })
            .collect()
    }

    pub fn has_cells(&self, body: usize) -> bool {
        self.body_of_active.contains(&(body as u32))
    }

    /// Heat [W] leaving `body` through its six sides, and the body that covers most of its underside.
    pub fn body_heat_paths(&self, body: usize, fluxes: &[[f64; 6]]) -> ([f64; 6], Option<usize>) {
        let mut heat = [0.0; 6];
        let mut area_below = vec![0.0; self.scene.bodies.len()];
        for i in (0..self.n_active()).filter(|&i| self.body_of_active[i] as usize == body) {
            for (side, &q) in self.neighbours[i].iter().enumerate() {
                let other = (q != NONE).then(|| self.body_of_active[q as usize] as usize);
                if other == Some(body) {
                    continue;
                }
                let area = self.side_area(i, side);
                let sign = if SIDES[side].1 { 1.0 } else { -1.0 };
                heat[side] += sign * fluxes[i][side] * area;
                if let (4, Some(b)) = (side, other) {
                    area_below[b] += area;
                }
            }
        }
        let below = (0..area_below.len())
            .filter(|&b| area_below[b] > 0.0)
            .max_by(|&a, &b| area_below[a].total_cmp(&area_below[b]));
        (heat, below)
    }

    /// Time for heat to diffuse across half of cell `i` at temperature `t` [s].
    pub fn diffusion_time(&self, i: usize, t: f64) -> f64 {
        let m = &self.materials[self.body_of_active[i] as usize];
        let d = self.widths(i).into_iter().fold(f64::INFINITY, f64::min);
        let k = m.conductivity_at(t.clamp(T_RANGE.0, T_RANGE.1));
        (self.cell_mass(i) / self.cell_volume(i)) * m.effective_cp_at(t) * 0.25 * d * d / k
    }

    /// Temperature slope `dT/dx` from each cell centre towards each side [K/m].
    pub fn side_slopes(&self, t: &[f64], fluxes: &[[f64; 6]]) -> Vec<[f32; 6]> {
        let k = self.conductivities(t);
        (0..self.n_active())
            .into_par_iter()
            .with_min_len(CHUNK)
            .map(|i| {
                if i >= self.n_free {
                    return [0.0; 6];
                }
                std::array::from_fn(|s| {
                    (-fluxes[i][s] / (k[i] * self.conductivity_factor(i, SIDES[s].0))) as f32
                })
            })
            .collect()
    }
}

/// Linear solver state that survives between nonlinear iterations and time steps.
#[derive(Default)]
pub(crate) struct LinearSolver {
    values: Vec<f64>,
    rhs: Vec<f64>,
    pre: Option<AmgPreconditioner>,
    /// Iterations right after the hierarchy was built.
    baseline: usize,
    /// Storage scale the hierarchy was built for.
    built_for: f64,
}

impl LinearSolver {
    /// Solves the assembled system for the unknowns `x`; `forcing` bounds how far the current
    /// residual has to drop when full accuracy is not needed yet.
    #[allow(clippy::too_many_arguments)]
    fn solve(
        &mut self,
        fvm: &ThermalFvm<'_>,
        x: &mut [f64],
        tol: f64,
        forcing: f64,
        storage_scale: f64,
        cancel: Option<&AtomicBool>,
        stats: &mut SolveStats,
    ) -> anyhow::Result<()> {
        let a = fvm.view(&self.values);
        let mut r = vec![0.0; x.len()];
        a.matvec(x, &mut r);
        for (ri, bi) in r.iter_mut().zip(&self.rhs) {
            *ri = bi - *ri;
        }
        let norm = |v: &[f64]| crate::multigrid::dot(v, v).sqrt();
        let start = norm(&r) / norm(&self.rhs).max(1e-300);
        let target = tol.max(forcing * start);
        if self.pre.is_none() || self.built_for != storage_scale {
            self.pre = None;
        }
        let mut fresh = false;
        for _ in 0..2 {
            let pre = self.pre.get_or_insert_with(|| {
                fresh = true;
                AmgPreconditioner::new(a)
            });
            let out = solve_amg_pcg(pre, a, &self.rhs, x, target, 400, cancel);
            stats.linear_iterations += out.iterations;
            stats.final_residual = out.rel_residual;
            if stats.residual_history.is_empty() {
                stats.residual_history = out.history;
            } else {
                stats.residual_history.push(out.rel_residual);
            }
            check_cancel(cancel)?;
            if fresh {
                self.baseline = out.iterations;
                self.built_for = storage_scale;
            } else if !out.converged || out.iterations > 2 * self.baseline + 8 {
                // The matrix has drifted away from the one the hierarchy was built for.
                self.pre = None;
                if !out.converged {
                    continue;
                }
            }
            break;
        }
        if x.iter().any(|v| !v.is_finite()) {
            anyhow::bail!("선형 솔버가 발산했습니다 (입력 물성/경계조건을 확인하세요) / Linear solver diverged");
        }
        Ok(())
    }
}

pub(crate) fn check_cancel(cancel: Option<&AtomicBool>) -> anyhow::Result<()> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        anyhow::bail!("사용자에 의해 3D 열해석이 취소되었습니다");
    }
    Ok(())
}

impl ThermalFvm<'_> {
    /// One nonlinear steady iteration. Returns the largest temperature change [K].
    pub fn steady_iteration(
        &self,
        t: &mut [f64],
        load: &[f64],
        flow: Option<FlowSlices<'_>>,
        solver: &mut LinearSolver,
        cancel: Option<&AtomicBool>,
        stats: &mut SolveStats,
    ) -> anyhow::Result<f64> {
        let source = self.source_vector(load);
        self.assemble(t, &source, flow, None, &mut solver.values, &mut solver.rhs);
        let mut x = t[..self.n_free].to_vec();
        solver.solve(self, &mut x, 1e-11, 1e-3, 0.0, cancel, stats)?;
        stats.nonlinear_iterations += 1;
        let mut delta = 0.0_f64;
        for (ti, xi) in t.iter_mut().zip(&x) {
            let next = xi.clamp(1.0, 20_000.0);
            delta = delta.max((next - *ti).abs());
            *ti = next;
        }
        Ok(delta)
    }

    /// Specific enthalpy of the unknown cells [J/kg].
    pub fn enthalpies(&self, t: &[f64]) -> Vec<f64> {
        (0..self.n_free)
            .map(|i| self.materials[self.body_of_active[i] as usize].enthalpy_at(t[i]))
            .collect()
    }

    /// Solves `m (H(T) - h_start) / tau = net heat(T)`; updates `t` and returns the new enthalpies.
    #[allow(clippy::too_many_arguments)]
    fn implicit_stage(
        &self,
        t: &mut [f64],
        h_start: &[f64],
        tau: f64,
        source: &[f64],
        flow: Option<FlowSlices<'_>>,
        solver: &mut LinearSolver,
        cancel: Option<&AtomicBool>,
        stats: &mut SolveStats,
    ) -> anyhow::Result<Vec<f64>> {
        let mass: Vec<f64> = (0..self.n_free).map(|i| self.cell_mass(i) / tau).collect();
        let material = |i: usize| &self.materials[self.body_of_active[i] as usize];
        let mut h = self.enthalpies(t);
        let has_pcm = self.materials.iter().any(SolidMaterial::is_phase_change);
        let max_iter = if has_pcm { 60 } else { 12 };
        let mut diag = vec![0.0; self.n_free];
        let mut rhs = vec![0.0; self.n_free];
        let mut converged = false;
        for _ in 0..max_iter {
            for i in 0..self.n_free {
                let cp = material(i).effective_cp_at(t[i]);
                diag[i] = mass[i] * cp;
                rhs[i] = mass[i] * (h_start[i] - h[i] + cp * t[i]);
            }
            self.assemble(
                t,
                source,
                flow,
                Some((&diag, &rhs)),
                &mut solver.values,
                &mut solver.rhs,
            );
            let mut x = t[..self.n_free].to_vec();
            solver.solve(self, &mut x, 1e-11, 1e-3, tau, cancel, stats)?;
            stats.nonlinear_iterations += 1;
            // Enthalpy is the conserved variable: advance it along the tangent and recover the
            // temperature from it, so a cell cannot jump over its melting range.
            let mut delta = 0.0_f64;
            for i in 0..self.n_free {
                let m = material(i);
                h[i] += m.effective_cp_at(t[i]) * (x[i] - t[i]);
                let next = m.temperature_from_enthalpy(h[i]).clamp(1.0, 20_000.0);
                delta = delta.max((next - t[i]).abs()).max((x[i] - next).abs());
                t[i] = next;
            }
            if delta < 1e-4 {
                converged = true;
                break;
            }
        }
        stats.converged &= converged;
        Ok(h)
    }

    /// Advances one time step of length `dt` with constant source and flow state.
    ///
    /// `damped` replaces SDIRK2 by four backward-Euler quarter steps (Rannacher start-up), which
    /// removes the overshoot caused by an initial jump between the solid and its surroundings.
    /// Returns the heat exchanged during the step [J] by category.
    #[allow(clippy::too_many_arguments)]
    pub fn time_step(
        &self,
        t: &mut [f64],
        h: &mut Vec<f64>,
        dt: f64,
        damped: bool,
        load: &[f64],
        flow: Option<FlowSlices<'_>>,
        solver: &mut LinearSolver,
        cancel: Option<&AtomicBool>,
        stats: &mut SolveStats,
    ) -> anyhow::Result<HeatRates> {
        let source = self.source_vector(load);
        let mut heat = HeatRates::default();
        if damped {
            for _ in 0..4 {
                *h = self.implicit_stage(t, h, 0.25 * dt, &source, flow, solver, cancel, stats)?;
                heat.add_scaled(&self.heat_rates(t, load, flow), 0.25 * dt);
            }
            return Ok(heat);
        }
        let gamma = 1.0 - std::f64::consts::FRAC_1_SQRT_2;
        let h1 = self.implicit_stage(t, h, gamma * dt, &source, flow, solver, cancel, stats)?;
        heat.add_scaled(&self.heat_rates(t, load, flow), (1.0 - gamma) * dt);
        let w = (1.0 - gamma) / gamma;
        let start: Vec<f64> = h.iter().zip(&h1).map(|(a, b)| a + w * (b - a)).collect();
        *h = self.implicit_stage(t, &start, gamma * dt, &source, flow, solver, cancel, stats)?;
        heat.add_scaled(&self.heat_rates(t, load, flow), gamma * dt);
        Ok(heat)
    }

    /// Heat stored between two enthalpy states [J].
    pub fn stored_heat(&self, from: &[f64], to: &[f64]) -> f64 {
        (0..self.n_free)
            .map(|i| self.cell_mass(i) * (to[i] - from[i]))
            .sum()
    }
}

/// Interpolation weights of one point: up to eight cells and the offsets from their centres.
#[derive(Clone, Debug)]
pub(crate) struct Stencil {
    entries: Vec<(u32, f32, [f32; 3])>,
}

impl Stencil {
    /// Weighted mean of a per-cell quantity.
    pub fn average(&self, value: impl Fn(usize) -> f32) -> f32 {
        self.entries
            .iter()
            .map(|&(a, w, _)| w * value(a as usize))
            .sum()
    }
}

/// Solved temperature field on the solver grid, sampled with flux-consistent reconstruction:
/// inside a cell the temperature follows the solved heat flux, so a point on a surface or on a
/// contact returns the surface temperature of its own side rather than a cell average.
#[derive(Clone, Debug)]
pub(crate) struct ThermalField {
    axes: [Axis; 3],
    active_of_cell: Vec<u32>,
    cell_of_active: Vec<u32>,
    body_of_active: Vec<u32>,
    t: Vec<f64>,
    slopes: Vec<[f32; 6]>,
    /// Coldest and hottest cell side of each body. Slopes along several axes add up at a corner of
    /// a staircase surface, which must not produce temperatures that occur nowhere in the body.
    range: Vec<(f64, f64)>,
}

impl ThermalField {
    pub fn new(fvm: &ThermalFvm<'_>, t: &[f64], slopes: Vec<[f32; 6]>) -> Self {
        let mut range = vec![(f64::INFINITY, f64::NEG_INFINITY); fvm.scene.bodies.len()];
        for (i, slope) in slopes.iter().enumerate() {
            let w = fvm.widths(i);
            let r = &mut range[fvm.body_of_active[i] as usize];
            for (side, &(axis, up)) in SIDES.iter().enumerate() {
                let half = if up { 0.5 } else { -0.5 } * w[axis];
                let ts = t[i] + slope[side] as f64 * half;
                *r = (r.0.min(ts), r.1.max(ts));
            }
        }
        Self {
            range,
            axes: fvm.axes.clone(),
            active_of_cell: fvm.active_of_cell.clone(),
            cell_of_active: fvm.cell_of_active.clone(),
            body_of_active: fvm.body_of_active.clone(),
            t: t.to_vec(),
            slopes,
        }
    }

    fn dims(&self) -> [usize; 3] {
        std::array::from_fn(|a| self.axes[a].len())
    }

    /// Active cell containing `p`, or the closest one no further than `reach` from `p`.
    pub fn cell_at(&self, p: DVec3, body: Option<u32>, reach: f64) -> Option<u32> {
        let dims = self.dims();
        let accept =
            |a: u32| a != NONE && body.is_none_or(|b| self.body_of_active[a as usize] == b);
        let home: [usize; 3] = std::array::from_fn(|a| self.axes[a].locate(p[a]));
        let first = self.active_of_cell[ravel(home, dims)];
        // Points outside the grid are clamped to it by `locate`, so check the distance as well.
        let gap2 = |c: [usize; 3]| -> f64 {
            (0..3)
                .map(|a| {
                    let f = &self.axes[a].faces;
                    (f[c[a]] - p[a]).max(p[a] - f[c[a] + 1]).max(0.0).powi(2)
                })
                .sum()
        };
        let limit = reach * reach * (1.0 + 1e-6);
        if accept(first) && gap2(home) <= limit {
            return Some(first);
        }
        let range: [std::ops::RangeInclusive<usize>; 3] = std::array::from_fn(|a| {
            self.axes[a].locate(p[a] - reach)..=self.axes[a].locate(p[a] + reach)
        });
        let mut best = (limit, None);
        for k in range[2].clone() {
            for j in range[1].clone() {
                for i in range[0].clone() {
                    let a = self.active_of_cell[ravel([i, j, k], dims)];
                    let d2 = gap2([i, j, k]);
                    if accept(a) && d2 <= best.0 {
                        best = (d2, Some(a));
                    }
                }
            }
        }
        best.1
    }

    /// Weights for point `p`, using only cells of `body`.
    pub fn stencil(&self, p: DVec3, body: u32, reach: f64) -> Option<Stencil> {
        let dims = self.dims();
        let br: [(usize, usize, f64); 3] = std::array::from_fn(|a| self.axes[a].bracket(p[a]));
        let mut entries: Vec<(u32, f32, [f32; 3])> = Vec::with_capacity(8);
        let entry = |c: [usize; 3], a: u32, w: f64| -> (u32, f32, [f32; 3]) {
            let off = std::array::from_fn(|ax| {
                let d = self.axes[ax].widths[c[ax]];
                let o = (p[ax] - self.axes[ax].centers[c[ax]]).clamp(-d, d);
                // The gridded body ends at a side without a neighbour of its own, although the
                // real surface may lie a little further out: the side has the surface temperature.
                let inside = step(c, 2 * ax + usize::from(o > 0.0), dims).is_some_and(|q| {
                    let b = self.active_of_cell[ravel(q, dims)];
                    b != NONE && self.body_of_active[b as usize] == self.body_of_active[a as usize]
                });
                let limit = if inside { d } else { 0.5 * d };
                o.clamp(-limit, limit) as f32
            });
            (a, w as f32, off)
        };
        for corner in 0..8usize {
            let mut w = 1.0;
            let c: [usize; 3] = std::array::from_fn(|a| {
                let (lo, hi, f) = br[a];
                let up = corner >> a & 1 == 1;
                w *= if up { f } else { 1.0 - f };
                if up {
                    hi
                } else {
                    lo
                }
            });
            let a = self.active_of_cell[ravel(c, dims)];
            if w > 1e-9 && a != NONE && self.body_of_active[a as usize] == body {
                entries.push(entry(c, a, w));
            }
        }
        if entries.is_empty() {
            let a = self
                .cell_at(p, Some(body), reach)
                .or_else(|| self.cell_at(p, None, reach))?;
            let c = unravel(self.cell_of_active[a as usize] as usize, dims);
            entries.push(entry(c, a, 1.0));
        }
        let sum: f32 = entries.iter().map(|e| e.1).sum();
        for e in &mut entries {
            e.1 /= sum;
        }
        Some(Stencil { entries })
    }

    pub fn eval(&self, s: &Stencil) -> f64 {
        let Some(&(first, ..)) = s.entries.first() else {
            return f64::NAN;
        };
        // All cells of a stencil belong to the same body.
        let (lo, hi) = self.range[self.body_of_active[first as usize] as usize];
        let t: f64 = s
            .entries
            .iter()
            .map(|&(a, w, off)| {
                let a = a as usize;
                let slope = &self.slopes[a];
                let shift: f64 = (0..3)
                    .map(|ax| slope[2 * ax + usize::from(off[ax] > 0.0)] as f64 * off[ax] as f64)
                    .sum();
                w as f64 * (self.t[a] + shift)
            })
            .sum();
        t.clamp(lo, hi)
    }

    /// Temperature at `p`; `None` when no solid lies within `reach`.
    pub fn sample(&self, p: DVec3, reach: f64) -> Option<f64> {
        let a = self.cell_at(p, None, reach)?;
        let s = self.stencil(p, self.body_of_active[a as usize], reach)?;
        Some(self.eval(&s))
    }
}

pub(crate) fn ravel(c: [usize; 3], dims: [usize; 3]) -> usize {
    c[0] + dims[0] * (c[1] + dims[1] * c[2])
}

pub(crate) fn unravel(g: usize, dims: [usize; 3]) -> [usize; 3] {
    [g % dims[0], g / dims[0] % dims[1], g / (dims[0] * dims[1])]
}

fn step(c: [usize; 3], side: usize, dims: [usize; 3]) -> Option<[usize; 3]> {
    let (axis, up) = SIDES[side];
    let mut q = c;
    if up {
        q[axis] += 1;
        (q[axis] < dims[axis]).then_some(q)
    } else {
        q[axis] = q[axis].checked_sub(1)?;
        Some(q)
    }
}

fn validate(scene: &ThermalScene3D) -> anyhow::Result<()> {
    if scene.bodies.is_empty() {
        anyhow::bail!("3D 해석 대상 부품(Body)이 없습니다");
    }
    for (name, v) in [
        ("t_ambient_k", scene.t_ambient_k),
        ("h_conv_w_m2_k", scene.h_conv_w_m2_k),
        ("initial_temperature_k", scene.initial_temperature_k),
        ("transient_duration_s", scene.transient_duration_s),
        ("transient_dt_s", scene.transient_dt_s),
    ] {
        if !v.is_finite() {
            anyhow::bail!("해석 입력값 {name}이(가) 유효한 숫자가 아닙니다 / {name} is not finite");
        }
    }
    for b in &scene.bodies {
        let m = b.effective_material();
        let numbers = [
            b.heat_power_w,
            b.fixed_temperature_k.unwrap_or(300.0),
            m.k_300_w_m_k,
            m.dk_dt,
            m.anisotropy_z_ratio,
            m.rho_kg_m3,
            m.cp_j_kg_k,
            m.emissivity,
        ];
        if numbers.iter().any(|v| !v.is_finite()) || m.rho_kg_m3 <= 0.0 || m.cp_j_kg_k <= 0.0 {
            anyhow::bail!(
                "'{}' 부품의 발열량 또는 물성이 유효하지 않습니다 / Invalid heat load or material on '{}'",
                b.name,
                b.name
            );
        }
        let (mn, mx) = b.mesh.bounds();
        if mn.iter().chain(&mx).any(|v| !v.is_finite()) {
            anyhow::bail!(
                "'{}' 부품의 형상 좌표가 유효하지 않습니다 / Invalid geometry on '{}'",
                b.name,
                b.name
            );
        }
    }
    Ok(())
}

/// Contact resistance between each pair of bodies [m^2 K/W], row-major.
fn contact_table(scene: &ThermalScene3D) -> Vec<f64> {
    let n = scene.bodies.len();
    let mut table = vec![scene.default_contact_resistance_m2_k_w.max(0.0); n * n];
    let matches = |i: usize, name: &str| scene.bodies[i].name.eq_ignore_ascii_case(name);
    for ci in &scene.contact_interfaces {
        for a in (0..n).filter(|&i| matches(i, &ci.body_a)) {
            for b in (0..n).filter(|&i| matches(i, &ci.body_b)) {
                table[a * n + b] = ci.resistance_m2_k_w.max(0.0);
                table[b * n + a] = ci.resistance_m2_k_w.max(0.0);
            }
        }
    }
    table
}

/// Boundary condition override per body and side: wildcards first, then named bodies.
fn face_bc_table(scene: &ThermalScene3D) -> Vec<[Option<FaceBoundaryKind>; 6]> {
    let mut table = vec![[None; 6]; scene.bodies.len()];
    let target = |name: &Option<String>| {
        name.as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "*")
            .map(str::to_owned)
    };
    for named in [false, true] {
        for bc in &scene.face_bcs {
            let name = target(&bc.body_name);
            if name.is_some() != named {
                continue;
            }
            for (row, body) in table.iter_mut().zip(&scene.bodies) {
                if name
                    .as_deref()
                    .is_none_or(|n| body.name.trim().eq_ignore_ascii_case(n))
                {
                    row[side_index(bc.side)] = Some(bc.kind);
                }
            }
        }
    }
    table
}

/// Grid cells occupied by a body.
fn voxelize(shape: &VolumeShape, mesh: &TriMesh, axes: &[Axis; 3], dims: [usize; 3]) -> Vec<u32> {
    match *shape {
        VolumeShape::Box { min, max } => {
            let r: [std::ops::Range<usize>; 3] =
                std::array::from_fn(|a| axes[a].cover(min[a] as f64, max[a] as f64));
            let mut out = Vec::with_capacity(r[0].len() * r[1].len() * r[2].len());
            for k in r[2].clone() {
                for j in r[1].clone() {
                    out.extend(r[0].clone().map(|i| ravel([i, j, k], dims) as u32));
                }
            }
            out
        }
        VolumeShape::CylinderZ {
            center_xy,
            z0,
            z1,
            r_inner,
            r_outer,
        } => {
            let (cx, cy) = (center_xy[0] as f64, center_xy[1] as f64);
            let (ri, ro) = (r_inner as f64, r_outer as f64);
            let mut disc = Vec::new();
            let mut nearest = (f64::INFINITY, 0);
            for j in axes[1].cover(cy - ro, cy + ro) {
                for i in axes[0].cover(cx - ro, cx + ro) {
                    let r = (axes[0].centers[i] - cx).hypot(axes[1].centers[j] - cy);
                    if (ri..=ro).contains(&r) {
                        disc.push([i, j]);
                    }
                    let off = (r - 0.5 * (ri + ro)).abs();
                    if off < nearest.0 {
                        nearest = (off, ravel([i, j, 0], dims));
                    }
                }
            }
            if disc.is_empty() && nearest.0.is_finite() {
                let c = unravel(nearest.1, dims);
                disc.push([c[0], c[1]]);
            }
            axes[2]
                .cover(z0 as f64, z1 as f64)
                .flat_map(|k| {
                    disc.iter()
                        .map(move |&[i, j]| ravel([i, j, k], dims) as u32)
                })
                .collect()
        }
        VolumeShape::CustomMesh => {
            let mut cells = scanline(mesh, axes, dims);
            let real = BodyMetrics::from_mesh(mesh);
            let volume = |cells: &[u32]| -> f64 {
                cells
                    .iter()
                    .map(|&c| {
                        let ijk = unravel(c as usize, dims);
                        (0..3).map(|a| axes[a].widths[ijk[a]]).product::<f64>()
                    })
                    .sum()
            };
            // Walls thinner than a cell (sheet metal, shells) slip between the scan lines.
            if cells.is_empty() || (real.closed && volume(&cells) < 0.5 * real.volume) {
                cells.extend(surface_cells(mesh, axes, dims));
                cells.sort_unstable();
                cells.dedup();
            }
            cells
        }
    }
}

/// Cells whose centre is inside a closed mesh, by counting crossings along `z` scan lines.
fn scanline(mesh: &TriMesh, axes: &[Axis; 3], dims: [usize; 3]) -> Vec<u32> {
    let columns = dims[0] * dims[1];
    // A small shift keeps the lines off shared edges and vertices of axis-aligned geometry.
    let line = |a: usize, i: usize, shift: f64| axes[a].centers[i] + shift * axes[a].widths[i];
    let (sx, sy) = (1.37e-4, -2.11e-4);
    let tris: Vec<[DVec3; 3]> = triangles(mesh).collect();
    let mut hits: Vec<Vec<f64>> = vec![Vec::new(); columns];
    let lines_x: Vec<f64> = (0..dims[0]).map(|i| line(0, i, sx)).collect();
    let lines_y: Vec<f64> = (0..dims[1]).map(|j| line(1, j, sy)).collect();
    let span = |lines: &[f64], v: [f64; 3]| {
        let lo = v[0].min(v[1]).min(v[2]);
        let hi = v[0].max(v[1]).max(v[2]);
        lines.partition_point(|&l| l < lo)..lines.partition_point(|&l| l <= hi)
    };
    for [a, b, c] in &tris {
        let (e1, e2) = (*b - *a, *c - *a);
        let det = e1.x * e2.y - e1.y * e2.x;
        if det == 0.0 {
            continue;
        }
        for j in span(&lines_y, [a.y, b.y, c.y]) {
            for i in span(&lines_x, [a.x, b.x, c.x]) {
                let (px, py) = (lines_x[i] - a.x, lines_y[j] - a.y);
                let u = (px * e2.y - py * e2.x) / det;
                let v = (e1.x * py - e1.y * px) / det;
                if u >= 0.0 && v >= 0.0 && u + v <= 1.0 {
                    hits[i + j * dims[0]].push(a.z + u * e1.z + v * e2.z);
                }
            }
        }
    }
    hits.into_par_iter()
        .enumerate()
        .flat_map_iter(|(col, mut z)| {
            z.sort_by(f64::total_cmp);
            let (i, j) = (col % dims[0], col / dims[0]);
            let mut out = Vec::new();
            for &[enter, leave] in z.as_chunks::<2>().0 {
                let lo = axes[2].centers.partition_point(|&c| c < enter);
                let hi = axes[2].centers.partition_point(|&c| c < leave);
                out.extend((lo..hi).map(|k| ravel([i, j, k], dims) as u32));
            }
            out
        })
        .collect()
}

/// Cells touched by the surface of a mesh.
fn surface_cells(mesh: &TriMesh, axes: &[Axis; 3], dims: [usize; 3]) -> Vec<u32> {
    let h = axes
        .iter()
        .flat_map(|a| a.widths.iter().copied())
        .fold(f64::INFINITY, f64::min)
        .max(
            1e-3 * axes
                .iter()
                .map(|a| a.faces[a.len()] - a.faces[0])
                .fold(0.0, f64::max),
        );
    let mut out = Vec::new();
    for [a, b, c] in triangles(mesh) {
        let edge = (b - a).length().max((c - a).length()).max((c - b).length());
        let n = ((2.0 * edge / h).ceil() as usize).clamp(1, 256);
        for i in 0..=n {
            for j in 0..=n - i {
                let (u, v) = (i as f64 / n as f64, j as f64 / n as f64);
                let p = a + u * (b - a) + v * (c - a);
                let cell = std::array::from_fn(|ax| axes[ax].locate(p[ax]));
                out.push(ravel(cell, dims) as u32);
            }
        }
        if out.len() > 4_000_000 {
            out.sort_unstable();
            out.dedup();
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn voxel_metrics(
    cells: &[u32],
    stamp: &[u32],
    body: u32,
    axes: &[Axis; 3],
    dims: [usize; 3],
) -> BodyMetrics {
    let mut m = BodyMetrics {
        closed: true,
        ..Default::default()
    };
    for &c in cells {
        let ijk = unravel(c as usize, dims);
        let d: [f64; 3] = std::array::from_fn(|a| axes[a].widths[ijk[a]]);
        m.volume += d[0] * d[1] * d[2];
        let area = [d[1] * d[2], d[0] * d[2], d[0] * d[1]];
        for (s, &(axis, _)) in SIDES.iter().enumerate() {
            if step(ijk, s, dims).is_none_or(|q| stamp[ravel(q, dims)] != body) {
                m.wetted[s] += area[axis];
                m.section[axis] += 0.5 * area[axis];
            }
        }
    }
    m
}
