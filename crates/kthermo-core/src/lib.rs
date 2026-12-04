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
pub mod optimize_uq;
pub mod post3d;
pub mod project;
pub mod psychrometrics;
pub mod radiation_s2s;
pub mod reliability;
pub mod report;
pub mod solver3d;
pub mod solver_accel;
pub mod streamtrace;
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
            // Google Turbo, sampled every 0.1 (perceptually smoother than the old 7-stop ramp)
            Self::Turbo => &[
                [0.190, 0.072, 0.232],
                [0.276, 0.421, 0.891],
                [0.158, 0.736, 0.923],
                [0.103, 0.897, 0.715],
                [0.388, 0.993, 0.381],
                [0.644, 0.990, 0.234],
                [0.881, 0.867, 0.210],
                [0.993, 0.650, 0.171],
                [0.936, 0.378, 0.075],
                [0.771, 0.172, 0.015],
                [0.480, 0.016, 0.011],
            ],
            // matplotlib Inferno, sampled every 0.1
            Self::Inferno => &[
                [0.001, 0.000, 0.014],
                [0.087, 0.044, 0.224],
                [0.258, 0.039, 0.406],
                [0.416, 0.090, 0.433],
                [0.578, 0.148, 0.404],
                [0.735, 0.216, 0.330],
                [0.865, 0.317, 0.226],
                [0.954, 0.469, 0.099],
                [0.988, 0.645, 0.040],
                [0.964, 0.843, 0.273],
                [0.988, 0.998, 0.645],
            ],
            // matplotlib Viridis, sampled every 0.1
            Self::Viridis => &[
                [0.267, 0.005, 0.329],
                [0.283, 0.141, 0.458],
                [0.254, 0.265, 0.530],
                [0.207, 0.372, 0.553],
                [0.164, 0.471, 0.558],
                [0.128, 0.567, 0.551],
                [0.135, 0.659, 0.518],
                [0.267, 0.749, 0.441],
                [0.478, 0.821, 0.317],
                [0.741, 0.873, 0.150],
                [0.993, 0.906, 0.144],
            ],
            // Moreland diverging Cool-Warm, sampled every 0.125
            Self::Coolwarm => &[
                [0.230, 0.299, 0.754],
                [0.384, 0.510, 0.918],
                [0.554, 0.690, 0.996],
                [0.721, 0.814, 0.976],
                [0.865, 0.865, 0.865],
                [0.958, 0.770, 0.677],
                [0.958, 0.604, 0.483],
                [0.869, 0.380, 0.300],
                [0.706, 0.016, 0.150],
            ],
        };
        // NaN (e.g. void/fluid cells) maps to the low end instead of propagating NaN colors
        let t = if t.is_finite() {
            t.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let x = t * (stops.len() - 1) as f32;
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

#[cfg(test)]
mod colormap_tests {
    use super::ColormapKind;

    #[test]
    fn colormaps_are_finite_and_in_range_including_nan_input() {
        for cm in ColormapKind::ALL {
            for t in [
                f32::NAN,
                -1.0,
                0.0,
                0.33,
                0.5,
                0.999,
                1.0,
                2.0,
                f32::INFINITY,
            ] {
                let c = cm.sample(t);
                assert!(
                    c.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
                    "{cm:?} t={t} -> {c:?}"
                );
            }
        }
    }

    #[test]
    fn sequential_maps_increase_in_luminance() {
        let lum = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        for cm in [
            ColormapKind::Inferno,
            ColormapKind::Viridis,
            ColormapKind::Ironbow,
        ] {
            assert!(lum(cm.sample(1.0)) > lum(cm.sample(0.0)) + 0.5, "{cm:?}");
        }
    }
}
