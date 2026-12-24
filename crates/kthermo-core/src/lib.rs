//! `kthermo-core`: Expert-grade pure-Rust thermodynamics, heat-exchanger, and 3D thermal FEA/FVM solver.

pub mod benchmarks;
pub mod cad_step_iges;
pub mod cfd3d;
pub mod cfd_channel;
pub mod cycles;
pub mod doe;
pub mod export_cae;
pub mod flow_network;
pub mod fluids;
pub mod hx;
pub mod industry_physics;
pub mod jedec;
pub mod materials;
pub mod mesh3d;
pub mod multigrid;
pub mod optimize_uq;
pub mod post3d;
pub mod project;
pub mod psychrometrics;
pub mod radiation_s2s;
pub mod reliability;
pub mod report;
pub mod solver3d;
pub mod solver_accel;
mod thermal_fvm;
pub mod topology_opt;
pub mod updater;

use serde::{Deserialize, Serialize};

/// Scientific colormaps for thermal imaging & 3D mesh export.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColormapKind {
    Turbo,
    Inferno,
    Ironbow,
    Viridis,
    Coolwarm,
}

impl ColormapKind {
    pub const ALL: [ColormapKind; 5] = [
        Self::Ironbow,
        Self::Turbo,
        Self::Inferno,
        Self::Viridis,
        Self::Coolwarm,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Ironbow => "Ironbow (열화상 FLIR)",
            Self::Turbo => "Turbo (무지개 고정밀)",
            Self::Inferno => "Inferno (흑체 복사)",
            Self::Viridis => "Viridis (균일 지각)",
            Self::Coolwarm => "Cool-Warm (냉·온 대비)",
        }
    }

    /// Maps normalized scalar `t` in `0.0..=1.0` to sRGB `[r, g, b]` in `0.0..=1.0`.
    pub fn sample(self, t: f32) -> [f32; 3] {
        let stops: &[[f32; 3]] = match self {
            Self::Ironbow => &[
                [0.04, 0.02, 0.16],
                [0.20, 0.04, 0.48],
                [0.58, 0.06, 0.56],
                [0.86, 0.22, 0.22],
                [0.97, 0.56, 0.06],
                [0.99, 0.87, 0.25],
                [1.00, 0.99, 0.92],
            ],
            Self::Turbo => &[
                [0.19, 0.07, 0.23],
                [0.25, 0.42, 0.96],
                [0.10, 0.82, 0.78],
                [0.56, 0.96, 0.30],
                [0.98, 0.74, 0.14],
                [0.90, 0.26, 0.06],
                [0.48, 0.02, 0.01],
            ],
            Self::Inferno => &[
                [0.01, 0.01, 0.05],
                [0.26, 0.04, 0.41],
                [0.58, 0.15, 0.40],
                [0.87, 0.32, 0.23],
                [0.99, 0.65, 0.04],
                [0.99, 1.00, 0.64],
            ],
            Self::Viridis => &[
                [0.27, 0.00, 0.33],
                [0.23, 0.32, 0.55],
                [0.13, 0.57, 0.55],
                [0.37, 0.79, 0.38],
                [0.99, 0.91, 0.14],
            ],
            Self::Coolwarm => &[
                [0.23, 0.30, 0.75],
                [0.55, 0.69, 0.99],
                [0.87, 0.87, 0.87],
                [0.96, 0.60, 0.48],
                [0.71, 0.02, 0.15],
            ],
        };
        let x = t.clamp(0.0, 1.0) * (stops.len() - 1) as f32;
        let idx = (x.floor() as usize).min(stops.len() - 2);
        let frac = x - idx as f32;
        let a = stops[idx];
        let b = stops[idx + 1];
        [
            a[0] + frac * (b[0] - a[0]),
            a[1] + frac * (b[1] - a[1]),
            a[2] + frac * (b[2] - a[2]),
        ]
    }
}
