//! 3D triangle meshes, multi-body thermal assemblies, parametric engineering presets,
//! and CAD file I/O (STL ASCII/Binary, Wavefront OBJ, Binary glTF 2.0 `.glb` with vertex thermal colors).

use std::path::Path;

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::hx::HeatsinkParams;
use crate::materials::SolidMaterialId;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TriMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub indices: Vec<[u32; 3]>,
}

impl Default for TriMesh {
    fn default() -> Self {
        Self::new()
    }
}

impl TriMesh {
    pub fn new() -> Self {
        Self {
            positions: Vec::new(),
            normals: Vec::new(),
            indices: Vec::new(),
        }
    }

    pub fn recompute_normals(&mut self) {
        let mut accum = vec![Vec3::ZERO; self.positions.len()];
        for &[i0, i1, i2] in &self.indices {
            let (Some(&p0), Some(&p1), Some(&p2)) = (
                self.positions.get(i0 as usize),
                self.positions.get(i1 as usize),
                self.positions.get(i2 as usize),
            ) else {
                continue;
            };
            let v0 = Vec3::from_array(p0);
            let v1 = Vec3::from_array(p1);
            let v2 = Vec3::from_array(p2);
            let fnrm = (v1 - v0).cross(v2 - v0);
            accum[i0 as usize] += fnrm;
            accum[i1 as usize] += fnrm;
            accum[i2 as usize] += fnrm;
        }
        self.normals = accum
            .into_iter()
            .map(|n| n.try_normalize().unwrap_or(Vec3::Z).to_array())
            .collect();
    }

    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        if self.positions.is_empty() {
            return ([0.0; 3], [0.0; 3]);
        }
        let mut mn = Vec3::splat(f32::INFINITY);
        let mut mx = Vec3::splat(f32::NEG_INFINITY);
        for &p in &self.positions {
            let v = Vec3::from_array(p);
            mn = mn.min(v);
            mx = mx.max(v);
        }
        (mn.to_array(), mx.to_array())
    }

    pub fn append(&mut self, other: &TriMesh) {
        let base = self.positions.len() as u32;
        self.positions.extend_from_slice(&other.positions);
        if other.normals.len() == other.positions.len() {
            self.normals.extend_from_slice(&other.normals);
        } else {
            self.normals
                .extend(std::iter::repeat_n([0.0, 0.0, 1.0], other.positions.len()));
        }
        for &[a, b, c] in &other.indices {
            self.indices.push([base + a, base + b, base + c]);
        }
    }

    /// Creates an axis-aligned box with crisp per-face normals (`min` .. `max`).
    pub fn box_solid(min: [f32; 3], max: [f32; 3]) -> Self {
        let [x0, y0, z0] = min;
        let [x1, y1, z1] = max;
        let faces: [([[f32; 3]; 4], [f32; 3]); 6] = [
            // +Z top
            (
                [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
                [0.0, 0.0, 1.0],
            ),
            // -Z bottom
            (
                [[x0, y1, z0], [x1, y1, z0], [x1, y0, z0], [x0, y0, z0]],
                [0.0, 0.0, -1.0],
            ),
            // +X right
            (
                [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]],
                [1.0, 0.0, 0.0],
            ),
            // -X left
            (
                [[x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1]],
                [-1.0, 0.0, 0.0],
            ),
            // +Y back
            (
                [[x1, y1, z0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1]],
                [0.0, 1.0, 0.0],
            ),
            // -Y front
            (
                [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
                [0.0, -1.0, 0.0],
            ),
        ];
        let mut mesh = Self::new();
        for (quad, nrm) in faces {
            let b = mesh.positions.len() as u32;
            mesh.positions.extend_from_slice(&quad);
            mesh.normals.extend_from_slice(&[nrm; 4]);
            mesh.indices.push([b, b + 1, b + 2]);
            mesh.indices.push([b, b + 2, b + 3]);
        }
        mesh
    }

    /// Creates a solid or hollow tube/cylinder along the Z axis (`r_inner = 0.0` for solid cylinder).
    pub fn cylinder_z(
        center_xy: [f32; 2],
        z0: f32,
        z1: f32,
        r_inner: f32,
        r_outer: f32,
        segments: usize,
    ) -> Self {
        let segs = segments.max(12);
        let [cx, cy] = center_xy;
        let mut mesh = Self::new();
        let two_pi = std::f32::consts::TAU;

        for i in 0..segs {
            let a0 = two_pi * (i as f32) / (segs as f32);
            let a1 = two_pi * ((i + 1) as f32) / (segs as f32);
            let (c0, s0) = (a0.cos(), a0.sin());
            let (c1, s1) = (a1.cos(), a1.sin());

            // Outer wall
            let b = mesh.positions.len() as u32;
            mesh.positions.extend_from_slice(&[
                [cx + r_outer * c0, cy + r_outer * s0, z0],
                [cx + r_outer * c1, cy + r_outer * s1, z0],
                [cx + r_outer * c1, cy + r_outer * s1, z1],
                [cx + r_outer * c0, cy + r_outer * s0, z1],
            ]);
            mesh.normals.extend_from_slice(&[
                [c0, s0, 0.0],
                [c1, s1, 0.0],
                [c1, s1, 0.0],
                [c0, s0, 0.0],
            ]);
            mesh.indices.push([b, b + 1, b + 2]);
            mesh.indices.push([b, b + 2, b + 3]);

            if r_inner > 1e-5 {
                // Inner wall
                let bi = mesh.positions.len() as u32;
                mesh.positions.extend_from_slice(&[
                    [cx + r_inner * c1, cy + r_inner * s1, z0],
                    [cx + r_inner * c0, cy + r_inner * s0, z0],
                    [cx + r_inner * c0, cy + r_inner * s0, z1],
                    [cx + r_inner * c1, cy + r_inner * s1, z1],
                ]);
                mesh.normals.extend_from_slice(&[
                    [-c1, -s1, 0.0],
                    [-c0, -s0, 0.0],
                    [-c0, -s0, 0.0],
                    [-c1, -s1, 0.0],
                ]);
                mesh.indices.push([bi, bi + 1, bi + 2]);
                mesh.indices.push([bi, bi + 2, bi + 3]);

                // Top & bottom annulus caps
                let bt = mesh.positions.len() as u32;
                mesh.positions.extend_from_slice(&[
                    [cx + r_inner * c0, cy + r_inner * s0, z1],
                    [cx + r_outer * c0, cy + r_outer * s0, z1],
                    [cx + r_outer * c1, cy + r_outer * s1, z1],
                    [cx + r_inner * c1, cy + r_inner * s1, z1],
                ]);
                mesh.normals.extend_from_slice(&[[0.0, 0.0, 1.0]; 4]);
                mesh.indices.push([bt, bt + 1, bt + 2]);
                mesh.indices.push([bt, bt + 2, bt + 3]);

                let bb = mesh.positions.len() as u32;
                mesh.positions.extend_from_slice(&[
                    [cx + r_outer * c0, cy + r_outer * s0, z0],
                    [cx + r_inner * c0, cy + r_inner * s0, z0],
                    [cx + r_inner * c1, cy + r_inner * s1, z0],
                    [cx + r_outer * c1, cy + r_outer * s1, z0],
                ]);
                mesh.normals.extend_from_slice(&[[0.0, 0.0, -1.0]; 4]);
                mesh.indices.push([bb, bb + 1, bb + 2]);
                mesh.indices.push([bb, bb + 2, bb + 3]);
            } else {
                // Solid disc caps
                let bt = mesh.positions.len() as u32;
                mesh.positions.extend_from_slice(&[
                    [cx, cy, z1],
                    [cx + r_outer * c0, cy + r_outer * s0, z1],
                    [cx + r_outer * c1, cy + r_outer * s1, z1],
                ]);
                mesh.normals.extend_from_slice(&[[0.0, 0.0, 1.0]; 3]);
                mesh.indices.push([bt, bt + 1, bt + 2]);

                let bb = mesh.positions.len() as u32;
                mesh.positions.extend_from_slice(&[
                    [cx, cy, z0],
                    [cx + r_outer * c1, cy + r_outer * s1, z0],
                    [cx + r_outer * c0, cy + r_outer * s0, z0],
                ]);
                mesh.normals.extend_from_slice(&[[0.0, 0.0, -1.0]; 3]);
                mesh.indices.push([bb, bb + 1, bb + 2]);
            }
        }
        mesh
    }

    /// Generates a watertight, smoothly twisted cambered 3D turbine airfoil blade extruded along `+Z` (`z0..z1`).
    /// Cross-section uses a NACA-style thickness + parabolic camber distribution centered at `x = 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn extruded_airfoil(
        chord_m: f32,
        max_thickness_m: f32,
        camber_m: f32,
        z0: f32,
        z1: f32,
        twist_deg: f32,
        n_chord: usize,
        n_span: usize,
    ) -> Self {
        let nc = n_chord.max(10);
        let ns = n_span.max(4);
        // Closed 2D loop: upper LE->TE, then lower TE->LE. The profile has a blunt trailing edge, so
        // both trailing-edge points are distinct; only the leading edge is shared.
        let mut base_loop: Vec<[f32; 2]> = Vec::with_capacity(nc * 2);
        let profile_pt = |s: f32, upper: bool| -> [f32; 2] {
            // Cosine spacing concentrates resolution near the rounded leading edge
            let u = 0.5 * (1.0 - (std::f32::consts::PI * s).cos());
            let yt = max_thickness_m
                * (1.4845 * u.sqrt() - 0.6300 * u - 1.7580 * u * u + 1.4215 * u.powi(3)
                    - 0.4500 * u.powi(4));
            let yc = 4.0 * camber_m * u * (1.0 - u);
            let x = (u - 0.5) * chord_m;
            let y = if upper { yc + yt } else { yc - yt };
            [x, y]
        };
        for i in 0..=nc {
            let s = i as f32 / nc as f32;
            base_loop.push(profile_pt(s, true));
        }
        for i in (1..=nc).rev() {
            let s = i as f32 / nc as f32;
            base_loop.push(profile_pt(s, false));
        }
        let n_ring = base_loop.len();

        let mut mesh = Self::new();
        // Extrude rings from z0 to z1 with gentle aerodynamic twist
        for kz in 0..=ns {
            let fz = kz as f32 / ns as f32;
            let z = z0 + fz * (z1 - z0);
            let ang = (twist_deg * fz).to_radians();
            let (sa, ca) = ang.sin_cos();
            let taper = 1.0 - 0.12 * fz;
            for &[bx, by] in &base_loop {
                let sx = bx * taper;
                let sy = by * taper;
                let rx = sx * ca - sy * sa;
                let ry = sx * sa + sy * ca;
                mesh.positions.push([rx, ry, z]);
                mesh.normals.push([0.0, 0.0, 0.0]);
            }
        }
        // Side wall quads
        for kz in 0..ns {
            let r0 = (kz * n_ring) as u32;
            let r1 = ((kz + 1) * n_ring) as u32;
            for i in 0..n_ring {
                let ni = (i + 1) % n_ring;
                let a = r0 + i as u32;
                let b = r0 + ni as u32;
                let c = r1 + ni as u32;
                let d = r1 + i as u32;
                mesh.indices.push([a, c, b]);
                mesh.indices.push([a, d, c]);
            }
        }
        // Bottom cap (z = z0) and Top cap (z = z1) using centroid fan (airfoil is star-shaped around camber centroid)
        let bot_center_idx = mesh.positions.len() as u32;
        mesh.positions.push([0.0, camber_m * 0.55, z0]);
        mesh.normals.push([0.0, 0.0, -1.0]);
        for i in 0..n_ring {
            let ni = (i + 1) % n_ring;
            mesh.indices.push([bot_center_idx, i as u32, ni as u32]);
        }

        let top_ring_off = (ns * n_ring) as u32;
        let top_ang = twist_deg.to_radians();
        let (tsa, tca) = top_ang.sin_cos();
        let ty_c = camber_m * 0.55 * 0.88;
        let top_center_idx = mesh.positions.len() as u32;
        mesh.positions.push([-ty_c * tsa, ty_c * tca, z1]);
        mesh.normals.push([0.0, 0.0, 1.0]);
        for i in 0..n_ring {
            let ni = (i + 1) % n_ring;
            mesh.indices.push([
                top_center_idx,
                top_ring_off + ni as u32,
                top_ring_off + i as u32,
            ]);
        }

        mesh.recompute_normals();
        mesh
    }
}

/// Analytic volumetric shape hint for exact voxelization (falls back to ray-cast parity on `CustomMesh`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum VolumeShape {
    Box {
        min: [f32; 3],
        max: [f32; 3],
    },
    CylinderZ {
        center_xy: [f32; 2],
        z0: f32,
        z1: f32,
        r_inner: f32,
        r_outer: f32,
    },
    CustomMesh,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
pub enum HeatLoadProfile {
    /// Constant steady heat load `Q(t) = Q_0`.
    #[default]
    Constant,
    /// Step pulse (e.g. CPU turbo boost or peak charge): full power during `[t_on_s, t_off_s]`,
    /// otherwise `off_fraction * Q_0`.
    StepPulse {
        t_on_s: f64,
        t_off_s: f64,
        off_fraction: f64,
    },
    /// Periodic PWM / drive-cycle heat load with period `period_s` and duty cycle `0..=1`.
    PeriodicPwm {
        period_s: f64,
        duty_cycle: f64,
        low_fraction: f64,
    },
}

impl HeatLoadProfile {
    /// Instantaneous heat load multiplier `0.0..=1.0` at time `time_s` [s].
    pub fn scale_at(&self, time_s: f64) -> f64 {
        match *self {
            Self::Constant => 1.0,
            Self::StepPulse {
                t_on_s,
                t_off_s,
                off_fraction,
            } => {
                if time_s >= t_on_s && time_s <= t_off_s {
                    1.0
                } else {
                    off_fraction.clamp(0.0, 1.0)
                }
            }
            Self::PeriodicPwm {
                period_s,
                duty_cycle,
                low_fraction,
            } => {
                let p = period_s.max(0.1);
                let phase = (time_s.max(0.0) % p) / p;
                if phase <= duty_cycle.clamp(0.0, 1.0) {
                    1.0
                } else {
                    low_fraction.clamp(0.0, 1.0)
                }
            }
        }
    }

    /// Mean multiplier over `[t0_s, t1_s]`, integrated exactly so that pulses shorter than a time
    /// step still deliver the right energy.
    pub fn mean_scale(&self, t0_s: f64, t1_s: f64) -> f64 {
        let (t0, t1) = (t0_s.max(0.0), t1_s.max(0.0));
        if t1 - t0 < 1e-12 {
            return self.scale_at(t1);
        }
        match *self {
            Self::Constant => 1.0,
            Self::StepPulse {
                t_on_s,
                t_off_s,
                off_fraction,
            } => {
                let on = ((t1.min(t_off_s) - t0.max(t_on_s)) / (t1 - t0)).max(0.0);
                on + (1.0 - on) * off_fraction.clamp(0.0, 1.0)
            }
            Self::PeriodicPwm {
                period_s,
                duty_cycle,
                low_fraction,
            } => {
                let p = period_s.max(0.1);
                let duty = duty_cycle.clamp(0.0, 1.0);
                // Accumulated on-time since t = 0.
                let on_time = |t: f64| (t / p).floor() * duty * p + (t % p).min(duty * p);
                let on = ((on_time(t1) - on_time(t0)) / (t1 - t0)).clamp(0.0, 1.0);
                on + (1.0 - on) * low_fraction.clamp(0.0, 1.0)
            }
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BodyPart {
    pub name: String,
    pub material: SolidMaterialId,
    pub mesh: TriMesh,
    pub shape: VolumeShape,
    /// Total internal heat source in this body [W].
    pub heat_power_w: f64,
    /// Optional fixed Dirichlet temperature [K] on this body (e.g. constant-T steam core or cold plate).
    pub fixed_temperature_k: Option<f64>,
    /// Optional custom material override (`k_xy`, `k_z`, `rho`, `cp`, `emissivity`, `max_service_t_k`).
    #[serde(default)]
    pub custom_material: Option<crate::materials::SolidMaterial>,
    /// Optional time-varying transient heat load schedule (Constant / StepPulse / PeriodicPwm).
    #[serde(default)]
    pub load_profile: HeatLoadProfile,
}

impl BodyPart {
    pub fn effective_material(&self) -> crate::materials::SolidMaterial {
        self.custom_material
            .clone()
            .unwrap_or_else(|| crate::materials::SolidMaterial::preset(self.material))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThermalPreset3D {
    CpuFinnedHeatsink,
    BatteryPackCooling,
    InsulatedSteamPipe,
    MultiChipPcb,
    JetEngineTurbineBlade,
    SealedChargerAdapter,
    HighPowerLedLamp,
    LaptopHeatpipeCooler,
    MotorDriverEnclosure,
}

impl ThermalPreset3D {
    pub const ALL: [ThermalPreset3D; 9] = [
        Self::CpuFinnedHeatsink,
        Self::SealedChargerAdapter,
        Self::HighPowerLedLamp,
        Self::LaptopHeatpipeCooler,
        Self::MotorDriverEnclosure,
        Self::BatteryPackCooling,
        Self::MultiChipPcb,
        Self::InsulatedSteamPipe,
        Self::JetEngineTurbineBlade,
    ];

    pub fn label_ko(self) -> &'static str {
        match self {
            Self::CpuFinnedHeatsink => "CPU + 알루미늄 핀 방열판 (65W 공랭)",
            Self::BatteryPackCooling => "전기차 21700 배터리 팩 & 수냉 플레이트",
            Self::InsulatedSteamPipe => "고온 증기 배관 & 미네랄울 단열재",
            Self::MultiChipPcb => "멀티칩 인쇄회로기판 (SoC + VRM 발열)",
            Self::JetEngineTurbineBlade => {
                "제트엔진 고압 터빈 블레이드 (Inconel 718 + TBC + 내부 공랭)"
            }
            Self::SealedChargerAdapter => "고속 충전기 · 밀폐 플라스틱 어댑터 (25W 자연대류)",
            Self::HighPowerLedLamp => "고출력 LED 조명 방열 모듈 (45W)",
            Self::LaptopHeatpipeCooler => "노트북 · 미니PC 히트파이프 쿨러 (45W)",
            Self::MotorDriverEnclosure => "모터 드라이버 · 산업용 제어함 (60W)",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::CpuFinnedHeatsink => "CPU + Finned Aluminum Heatsink (65W)",
            Self::BatteryPackCooling => "EV 21700 Battery Module & Cold Plate",
            Self::InsulatedSteamPipe => "Insulated High-Temp Steam Pipe",
            Self::MultiChipPcb => "Multi-Chip FR-4 PCB (SoC + VRM)",
            Self::JetEngineTurbineBlade => "Jet Engine HPT Turbine Blade (Inconel 718 + YSZ TBC)",
            Self::SealedChargerAdapter => "Sealed GaN Fast Charger / Plastic Adapter (25W)",
            Self::HighPowerLedLamp => "High-Power LED Floodlight Heatsink Module (45W)",
            Self::LaptopHeatpipeCooler => "Laptop / Mini-PC Heat-Pipe Cooler (45W)",
            Self::MotorDriverEnclosure => "Motor Driver Industrial Enclosure (60W)",
        }
    }

    pub fn default_target_temp_c(self) -> f64 {
        match self {
            Self::JetEngineTurbineBlade => 1120.0,
            Self::BatteryPackCooling => 42.0,
            Self::InsulatedSteamPipe => 220.0,
            Self::SealedChargerAdapter => 75.0,
            Self::HighPowerLedLamp => 80.0,
            Self::LaptopHeatpipeCooler => 82.0,
            Self::MotorDriverEnclosure => 85.0,
            Self::MultiChipPcb => 85.0,
            Self::CpuFinnedHeatsink => 75.0,
        }
    }

    pub fn summary_ko(self) -> &'static str {
        match self {
            Self::CpuFinnedHeatsink => "데스크톱 CPU와 알루미늄 핀 방열판의 표준 공랭 시뮬레이션",
            Self::SealedChargerAdapter => {
                "팬 없는 밀폐형 GaN 충전기·어댑터 내부 발열과 외장 표면 온도 점검"
            }
            Self::HighPowerLedLamp => "야외·산업용 고출력 LED 기판 및 방사형 방열판 냉각 설계",
            Self::LaptopHeatpipeCooler => {
                "얇은 노트북·미니PC용 구리 히트파이프 + 알루미늄 핀 방열 성능 확인"
            }
            Self::MotorDriverEnclosure => {
                "밀폐/반밀폐 금속 제어함 내부 드라이버 칩과 외함 방열 분석"
            }
            Self::BatteryPackCooling => {
                "원통형 리튬이온 셀 급속충전 핫스팟 및 수냉 플레이트 온도 편차 검증"
            }
            Self::MultiChipPcb => "SoC·전원부(VRM)·기판(PCB) 다중 발열원 상호 열간섭 분석",
            Self::InsulatedSteamPipe => {
                "고온 배관 단열재 두께에 따른 외부 화상 방지 및 열손실 검증"
            }
            Self::JetEngineTurbineBlade => {
                "고온 가스터빈 블레이드 열차폐 코팅(TBC) 및 내부 공랭 해석"
            }
        }
    }

    pub fn summary_en(self) -> &'static str {
        match self {
            Self::CpuFinnedHeatsink => {
                "Standard desktop CPU with aluminum finned air-cooled heatsink"
            }
            Self::SealedChargerAdapter => {
                "Fanless sealed GaN charger internal & plastic housing touch temp"
            }
            Self::HighPowerLedLamp => {
                "Outdoor high-power LED board and aluminum heatsink cooling check"
            }
            Self::LaptopHeatpipeCooler => {
                "Slim laptop/mini-PC copper heat-pipe and remote fin cooling"
            }
            Self::MotorDriverEnclosure => {
                "Industrial motor driver power module inside aluminum enclosure"
            }
            Self::BatteryPackCooling => {
                "EV cylindrical cell hotspot and liquid cold-plate uniformity"
            }
            Self::MultiChipPcb => "Multi-source SoC, VRM & multi-layer PCB thermal crosstalk",
            Self::InsulatedSteamPipe => {
                "Steam pipe mineral-wool insulation thickness & surface safety"
            }
            Self::JetEngineTurbineBlade => "Aero HPT blade TBC ceramic coating & bleed-air cooling",
        }
    }
}

/// Thermal contact resistance between two touching solid bodies (`R''_c` in `[m^2·K/W]`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ContactInterface {
    pub body_a: String,
    pub body_b: String,
    /// Interfacial contact resistance `R''_c` [m^2·K/W] (e.g. `2.5e-5` for TIM, `2.0e-4` for dry bolted metal).
    pub resistance_m2_k_w: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FaceSide {
    NegX,
    PosX,
    NegY,
    PosY,
    NegZ,
    PosZ,
}

impl FaceSide {
    pub const ALL: [FaceSide; 6] = [
        Self::PosZ,
        Self::NegZ,
        Self::PosX,
        Self::NegX,
        Self::PosY,
        Self::NegY,
    ];

    pub fn label_ko(self) -> &'static str {
        match self {
            Self::PosZ => "+Z (상면)",
            Self::NegZ => "-Z (하면)",
            Self::PosX => "+X (우측면)",
            Self::NegX => "-X (좌측면)",
            Self::PosY => "+Y (후면)",
            Self::NegY => "-Y (전면)",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::PosZ => "+Z (Top)",
            Self::NegZ => "-Z (Bottom)",
            Self::PosX => "+X (Right)",
            Self::NegX => "-X (Left)",
            Self::PosY => "+Y (Back)",
            Self::NegY => "-Y (Front)",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum FaceBoundaryKind {
    Convection { h_w_m2_k: f64, t_amb_k: f64 },
    HeatFlux { q_w_m2: f64 },
    FixedTemp { t_k: f64 },
    Adiabatic,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FaceBoundaryPatch {
    /// Target body name (`None` or `"*"` applies to all exposed faces facing `side`).
    pub body_name: Option<String>,
    pub side: FaceSide,
    pub kind: FaceBoundaryKind,
}

/// Parametric EV cylindrical battery module + aluminum liquid cold-plate specification
/// (shared by KThermo's 3D FVM solver and Kreate 3D CAD live generator).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BatteryColdplateSpec {
    pub rows: usize,
    pub cols: usize,
    pub cell_diameter_m: f64,
    pub cell_height_m: f64,
    pub cell_gap_m: f64,
    pub coldplate_thickness_m: f64,
    pub heat_per_cell_w: f64,
    /// Optional hotspot multiplier on Cell (1,1) to simulate fast-charge or aging imbalance (`1.0` = uniform).
    pub hotspot_multiplier: f64,
    pub coolant_temp_k: f64,
    pub t_ambient_k: f64,
    pub tim_contact_r_m2_k_w: f64,
}

impl Default for BatteryColdplateSpec {
    fn default() -> Self {
        Self {
            rows: 2,
            cols: 4,
            cell_diameter_m: 0.021, // 21700 cell
            cell_height_m: 0.070,
            cell_gap_m: 0.004,
            coldplate_thickness_m: 0.006,
            heat_per_cell_w: 10.0,
            hotspot_multiplier: 2.4,
            coolant_temp_k: 295.15, // 22 °C liquid coolant
            t_ambient_k: 303.15,    // 30 °C ambient
            tim_contact_r_m2_k_w: 30e-6,
        }
    }
}

/// Named 3D virtual thermocouple probe at world coordinate `pos_m` [m].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ThermalProbe {
    pub name: String,
    pub pos_m: [f32; 3],
}

/// Production engineering design acceptance criteria for automated PASS / MARGINAL / FAIL audit.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EngineeringCriteria {
    /// Target allowable peak temperature [°C] (if `None`, uses each body's material `max_service_t_k`).
    pub target_max_temp_c: Option<f64>,
    /// Minimum required thermal safety margin below limit [°C] (`>= 10 °C` recommended).
    pub min_temp_margin_c: f64,
    /// Minimum required thermo-elastic stress Factor of Safety `FoS = yield / sigma_th` (`>= 1.5`).
    pub min_stress_fos: f64,
    /// Optional maximum allowable CFD pressure drop [Pa].
    pub max_pressure_drop_pa: Option<f64>,
    /// Maximum acceptable global FVM energy balance relative error (default `0.02` = 2%).
    pub max_energy_error: f64,
}

impl Default for EngineeringCriteria {
    fn default() -> Self {
        Self {
            target_max_temp_c: None,
            min_temp_margin_c: 10.0,
            min_stress_fos: 1.5,
            max_pressure_drop_pa: None,
            max_energy_error: 0.02,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum CadLengthUnit {
    /// Automatically detects mm vs m from bounding-box diagonal (`> 5.0` -> converts mm to m).
    #[default]
    AutoDetect,
    Millimeters,
    Meters,
    Inches,
}

impl CadLengthUnit {
    pub const ALL: [Self; 4] = [
        Self::AutoDetect,
        Self::Millimeters,
        Self::Meters,
        Self::Inches,
    ];

    pub fn label_ko(self) -> &'static str {
        match self {
            Self::AutoDetect => "자동 감지 (Auto)",
            Self::Millimeters => "밀리미터 (mm → m)",
            Self::Meters => "미터 (m)",
            Self::Inches => "인치 (inch → m)",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::AutoDetect => "Auto-Detect",
            Self::Millimeters => "Millimeters (mm)",
            Self::Meters => "Meters (m)",
            Self::Inches => "Inches (in)",
        }
    }
}

#[derive(Clone, Debug)]
pub struct CadImportResult {
    pub mesh: TriMesh,
    pub applied_unit: CadLengthUnit,
    pub scale_factor: f32,
    pub raw_max_dim: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ThermalScene3D {
    pub title: String,
    pub bodies: Vec<BodyPart>,
    /// Ambient fluid temperature [K].
    pub t_ambient_k: f64,
    /// Convective heat transfer coefficient `h` [W/(m^2·K)] on exposed surfaces.
    pub h_conv_w_m2_k: f64,
    /// Enable nonlinear Stefan-Boltzmann `T^4` surface thermal radiation.
    pub enable_radiation: bool,
    /// Insulate the minimum-Z bottom boundary (`z = z_min`).
    pub insulate_bottom: bool,
    /// Grid resolution along longest axis (`16..=80`).
    pub grid_resolution: usize,
    /// Transient simulation duration [s] (`0.0` = steady-state).
    pub transient_duration_s: f64,
    /// Transient time step [s].
    pub transient_dt_s: f64,
    /// Initial solid temperature [K] for transient analysis.
    pub initial_temperature_k: f64,
    /// Default interfacial thermal contact resistance `R''_c` [m^2·K/W] between any two distinct touching bodies.
    #[serde(default)]
    pub default_contact_resistance_m2_k_w: f64,
    /// Explicit per-pair contact resistances overriding `default_contact_resistance_m2_k_w`.
    #[serde(default)]
    pub contact_interfaces: Vec<ContactInterface>,
    /// Per-face directional boundary condition patches (`Convection`, `HeatFlux`, `FixedTemp`, `Adiabatic`).
    #[serde(default)]
    pub face_bcs: Vec<FaceBoundaryPatch>,
    /// Conjugate 1D/3D channel flow CFD & pressure-drop coupling settings.
    #[serde(default)]
    pub cfd: crate::cfd_channel::ChannelCfdConfig,
    /// Named virtual thermocouple probes sampled from the solved 3D temperature field.
    #[serde(default)]
    pub probes: Vec<ThermalProbe>,
    /// Engineering acceptance criteria for PASS / MARGINAL / FAIL design audit.
    #[serde(default)]
    pub criteria: EngineeringCriteria,
}

impl Default for ThermalScene3D {
    fn default() -> Self {
        Self::from_heatsink(&HeatsinkParams::default())
    }
}

impl ThermalScene3D {
    /// Temperature that thermal resistances refer to: the coolant inlet when the flow channel is
    /// solved, the ambient otherwise [K].
    pub fn coolant_reference_k(&self) -> f64 {
        if self.cfd.enabled {
            self.cfd.t_inlet_k
        } else {
            self.t_ambient_k
        }
    }

    pub fn from_preset(preset: ThermalPreset3D) -> Self {
        match preset {
            ThermalPreset3D::CpuFinnedHeatsink => Self::from_heatsink(&HeatsinkParams::default()),
            ThermalPreset3D::BatteryPackCooling => Self::battery_pack_scene(),
            ThermalPreset3D::InsulatedSteamPipe => Self::insulated_pipe_scene(),
            ThermalPreset3D::MultiChipPcb => Self::multichip_pcb_scene(),
            ThermalPreset3D::JetEngineTurbineBlade => Self::jet_turbine_blade_scene(),
            ThermalPreset3D::SealedChargerAdapter => Self::sealed_charger_scene(),
            ThermalPreset3D::HighPowerLedLamp => Self::led_lamp_scene(),
            ThermalPreset3D::LaptopHeatpipeCooler => Self::laptop_heatpipe_scene(),
            ThermalPreset3D::MotorDriverEnclosure => Self::motor_driver_scene(),
        }
    }

    pub fn from_heatsink(hp: &HeatsinkParams) -> Self {
        let hw = (hp.base_width_m * 0.5) as f32;
        let hl = (hp.base_length_m * 0.5) as f32;
        let bt = hp.base_thickness_m as f32;
        let fh = hp.fin_height_m as f32;
        let ft = hp.fin_thickness_m as f32;

        let mut bodies = Vec::new();

        // 1. Silicon CPU Die underneath center (32 mm x 32 mm x 1.5 mm)
        let die_half = (0.016_f32).min(hw * 0.6);
        let die_min = [-die_half, -die_half, -0.0022];
        let die_max = [die_half, die_half, -0.0006];
        bodies.push(BodyPart {
            name: "CPU_Die".into(),
            material: SolidMaterialId::SiliconDie,
            mesh: TriMesh::box_solid(die_min, die_max),
            shape: VolumeShape::Box {
                min: die_min,
                max: die_max,
            },
            heat_power_w: hp.heat_load_w,
            fixed_temperature_k: None,
            custom_material: None,
            load_profile: HeatLoadProfile::Constant,
        });

        // 2. Thermal Interface Paste (TIM) layer
        let tim_min = [-die_half, -die_half, -0.0006];
        let tim_max = [die_half, die_half, 0.0];
        bodies.push(BodyPart {
            name: "TIM_Layer".into(),
            material: SolidMaterialId::ThermalPasteTim,
            mesh: TriMesh::box_solid(tim_min, tim_max),
            shape: VolumeShape::Box {
                min: tim_min,
                max: tim_max,
            },
            heat_power_w: 0.0,
            fixed_temperature_k: None,
            custom_material: None,
            load_profile: HeatLoadProfile::Constant,
        });

        // 3. Heatsink Base + Extruded Fins merged or separate
        let base_min = [-hw, -hl, 0.0];
        let base_max = [hw, hl, bt];
        bodies.push(BodyPart {
            name: "Heatsink_Base".into(),
            material: hp.material,
            mesh: TriMesh::box_solid(base_min, base_max),
            shape: VolumeShape::Box {
                min: base_min,
                max: base_max,
            },
            heat_power_w: 0.0,
            fixed_temperature_k: None,
            custom_material: None,
            load_profile: HeatLoadProfile::Constant,
        });

        let n = hp.fin_count.max(2);
        let pitch = if n > 1 {
            (hp.base_width_m as f32 - ft) / (n - 1) as f32
        } else {
            0.0
        };
        for i in 0..n {
            let x0 = -hw + i as f32 * pitch;
            let x1 = (x0 + ft).min(hw);
            let f_min = [x0, -hl, bt];
            let f_max = [x1, hl, bt + fh];
            bodies.push(BodyPart {
                name: format!("Fin_{:02}", i + 1),
                material: hp.material,
                mesh: TriMesh::box_solid(f_min, f_max),
                shape: VolumeShape::Box {
                    min: f_min,
                    max: f_max,
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            });
        }

        // With an even fin count the centre line runs through a gap, so probe the fin next to it.
        let mid_fin_x = -hw + (n / 2) as f32 * pitch + 0.5 * ft;

        let rating = crate::hx::evaluate_heatsink(hp);
        Self {
            title: "CPU + Finned Heatsink".into(),
            bodies,
            t_ambient_k: hp.t_ambient_k,
            h_conv_w_m2_k: rating.h_conv_w_m2_k.max(8.0),
            enable_radiation: true,
            insulate_bottom: true,
            grid_resolution: 38,
            transient_duration_s: 0.0,
            transient_dt_s: 2.0,
            initial_temperature_k: hp.t_ambient_k,
            default_contact_resistance_m2_k_w: 0.0,
            contact_interfaces: Vec::new(),
            face_bcs: Vec::new(),
            cfd: crate::cfd_channel::ChannelCfdConfig {
                enabled: false,
                fluid: crate::fluids::FluidKind::Air,
                axis: crate::cfd_channel::CfdFlowAxis::PosY,
                inlet_velocity_m_s: hp.air_velocity_m_s.max(0.5),
                t_inlet_k: hp.t_ambient_k,
                ..Default::default()
            },
            probes: vec![
                ThermalProbe {
                    name: "TC1_Die_Center".into(),
                    pos_m: [0.0, 0.0, -0.0014],
                },
                ThermalProbe {
                    name: "TC2_Base_Center".into(),
                    pos_m: [0.0, 0.0, 0.5 * bt],
                },
                ThermalProbe {
                    name: "TC3_Fin_Tip".into(),
                    pos_m: [mid_fin_x, 0.0, bt + 0.9 * fh],
                },
            ],
            criteria: EngineeringCriteria::default(),
        }
    }

    /// Builds a parametric EV cylindrical battery module + aluminum liquid cold-plate + TIM thermal scene.
    pub fn from_battery_coldplate(spec: &BatteryColdplateSpec) -> Self {
        let rows = spec.rows.clamp(1, 6);
        let cols = spec.cols.clamp(1, 6);
        let r_cell = (spec.cell_diameter_m * 0.5).clamp(0.005, 0.025) as f32;
        let h_cell = spec.cell_height_m.clamp(0.03, 0.14) as f32;
        let pitch =
            (spec.cell_diameter_m + spec.cell_gap_m).max(spec.cell_diameter_m * 1.05) as f32;
        let plate_t = spec.coldplate_thickness_m.clamp(0.003, 0.020) as f32;
        let margin = 0.006_f32;
        let plate_w = (cols as f32 - 1.0) * pitch + 2.0 * r_cell + 2.0 * margin;
        let plate_l = (rows as f32 - 1.0) * pitch + 2.0 * r_cell + 2.0 * margin;

        let mut bodies = Vec::with_capacity(rows * cols + 1);
        let cp_min = [-0.5 * plate_w, -0.5 * plate_l, -plate_t];
        let cp_max = [0.5 * plate_w, 0.5 * plate_l, 0.0];
        bodies.push(BodyPart {
            name: "KThermo_Battery_ColdPlate".into(),
            material: SolidMaterialId::Aluminum6061,
            mesh: TriMesh::box_solid(cp_min, cp_max),
            shape: VolumeShape::Box {
                min: cp_min,
                max: cp_max,
            },
            heat_power_w: 0.0,
            fixed_temperature_k: Some(spec.coolant_temp_k),
            custom_material: None,
            load_profile: HeatLoadProfile::Constant,
        });

        let x0 = -0.5 * (cols as f32 - 1.0) * pitch;
        let y0 = -0.5 * (rows as f32 - 1.0) * pitch;
        for r in 0..rows {
            for c in 0..cols {
                let cx = x0 + c as f32 * pitch;
                let cy = y0 + r as f32 * pitch;
                let is_hotspot = r == 0 && c == 0 && spec.hotspot_multiplier > 1.01;
                let q = if is_hotspot {
                    spec.heat_per_cell_w * spec.hotspot_multiplier
                } else {
                    spec.heat_per_cell_w
                };
                let name = if is_hotspot {
                    format!("KThermo_Cell_{}_{}_HotSpot", r + 1, c + 1)
                } else {
                    format!("KThermo_Cell_{}_{}", r + 1, c + 1)
                };
                bodies.push(BodyPart {
                    name,
                    material: SolidMaterialId::LithiumIonCell,
                    mesh: TriMesh::cylinder_z([cx, cy], 0.0, h_cell, 0.0, r_cell, 20),
                    shape: VolumeShape::CylinderZ {
                        center_xy: [cx, cy],
                        z0: 0.0,
                        z1: h_cell,
                        r_inner: 0.0,
                        r_outer: r_cell,
                    },
                    heat_power_w: q,
                    fixed_temperature_k: None,
                    custom_material: None,
                    load_profile: HeatLoadProfile::Constant,
                });
            }
        }

        Self {
            title: format!("EV Battery {}×{} + Cold-Plate", rows, cols),
            bodies,
            t_ambient_k: spec.t_ambient_k,
            h_conv_w_m2_k: 12.0,
            enable_radiation: true,
            insulate_bottom: false,
            grid_resolution: 36,
            transient_duration_s: 0.0,
            transient_dt_s: 5.0,
            initial_temperature_k: spec.coolant_temp_k,
            default_contact_resistance_m2_k_w: spec.tim_contact_r_m2_k_w.max(0.0),
            contact_interfaces: Vec::new(),
            face_bcs: Vec::new(),
            cfd: crate::cfd_channel::ChannelCfdConfig {
                t_inlet_k: spec.coolant_temp_k,
                ..Default::default()
            },
            probes: vec![
                ThermalProbe {
                    name: "TC1_HotCell_Top".into(),
                    pos_m: [x0, y0, 0.9 * h_cell],
                },
                ThermalProbe {
                    name: "TC2_HotCell_Base".into(),
                    pos_m: [x0, y0, 0.005],
                },
            ],
            criteria: EngineeringCriteria {
                target_max_temp_c: Some(60.0),
                ..Default::default()
            },
        }
    }

    pub fn battery_pack_scene() -> Self {
        let mut bodies = Vec::new();
        // Liquid-cooled aluminum baseplate at 22 °C (295.15 K)
        let cp_min = [-0.030, -0.030, -0.005];
        let cp_max = [0.030, 0.030, 0.0];
        bodies.push(BodyPart {
            name: "Liquid_Cold_Plate".into(),
            material: SolidMaterialId::Aluminum6061,
            mesh: TriMesh::box_solid(cp_min, cp_max),
            shape: VolumeShape::Box {
                min: cp_min,
                max: cp_max,
            },
            heat_power_w: 0.0,
            fixed_temperature_k: Some(295.15),
            custom_material: None,
            load_profile: HeatLoadProfile::Constant,
        });

        // 4 x 21700 Cylindrical Li-Ion jellyroll cells (Cell #1 fast-charge load 18W, others 7W)
        let offsets = [
            ([-0.013, -0.013], 18.0, "Cell_1_HotSpot"),
            ([0.013, -0.013], 7.0, "Cell_2"),
            ([-0.013, 0.013], 7.0, "Cell_3"),
            ([0.013, 0.013], 7.0, "Cell_4"),
        ];
        for (xy, q, name) in offsets {
            bodies.push(BodyPart {
                name: name.into(),
                material: SolidMaterialId::LithiumIonCell,
                mesh: TriMesh::cylinder_z(xy, 0.0, 0.070, 0.0, 0.0105, 24),
                shape: VolumeShape::CylinderZ {
                    center_xy: xy,
                    z0: 0.0,
                    z1: 0.070,
                    r_inner: 0.0,
                    r_outer: 0.0105,
                },
                heat_power_w: q,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            });
        }

        Self {
            title: "EV 21700 Battery Pack".into(),
            bodies,
            t_ambient_k: 303.15,
            h_conv_w_m2_k: 12.0,
            enable_radiation: true,
            insulate_bottom: false,
            grid_resolution: 36,
            transient_duration_s: 0.0,
            transient_dt_s: 5.0,
            initial_temperature_k: 298.15,
            default_contact_resistance_m2_k_w: 0.0,
            contact_interfaces: Vec::new(),
            face_bcs: Vec::new(),
            cfd: crate::cfd_channel::ChannelCfdConfig {
                t_inlet_k: 303.15,
                ..Default::default()
            },
            probes: vec![
                ThermalProbe {
                    name: "TC1_Cell1_Top".into(),
                    pos_m: [-0.013, -0.013, 0.065],
                },
                ThermalProbe {
                    name: "TC2_Cell2_Top".into(),
                    pos_m: [0.013, -0.013, 0.065],
                },
            ],
            criteria: EngineeringCriteria {
                target_max_temp_c: Some(60.0),
                ..Default::default()
            },
        }
    }

    pub fn insulated_pipe_scene() -> Self {
        let bodies = vec![
            // Inner Stainless 304 Steam Pipe carrying 185 °C steam
            BodyPart {
                name: "Steam_Pipe_SS304".into(),
                material: SolidMaterialId::Stainless304,
                mesh: TriMesh::cylinder_z([0.0, 0.0], -0.060, 0.060, 0.022, 0.028, 32),
                shape: VolumeShape::CylinderZ {
                    center_xy: [0.0, 0.0],
                    z0: -0.060,
                    z1: 0.060,
                    r_inner: 0.022,
                    r_outer: 0.028,
                },
                heat_power_w: 0.0,
                fixed_temperature_k: Some(458.15), // 185 °C steam wall
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            // Outer Mineral Wool Insulation Jacket
            BodyPart {
                name: "Mineral_Insulation_Jacket".into(),
                material: SolidMaterialId::MineralInsulation,
                mesh: TriMesh::cylinder_z([0.0, 0.0], -0.060, 0.060, 0.028, 0.052, 32),
                shape: VolumeShape::CylinderZ {
                    center_xy: [0.0, 0.0],
                    z0: -0.060,
                    z1: 0.060,
                    r_inner: 0.028,
                    r_outer: 0.052,
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
        ];

        Self {
            title: "Insulated Steam Pipe".into(),
            bodies,
            t_ambient_k: 293.15,
            h_conv_w_m2_k: 14.0,
            enable_radiation: true,
            insulate_bottom: false,
            grid_resolution: 38,
            transient_duration_s: 0.0,
            transient_dt_s: 10.0,
            initial_temperature_k: 293.15,
            default_contact_resistance_m2_k_w: 0.0,
            contact_interfaces: Vec::new(),
            face_bcs: Vec::new(),
            cfd: crate::cfd_channel::ChannelCfdConfig {
                t_inlet_k: 293.15,
                axis: crate::cfd_channel::CfdFlowAxis::PosX,
                ..Default::default()
            },
            probes: vec![ThermalProbe {
                name: "TC1_Jacket_Outer".into(),
                pos_m: [0.050, 0.0, 0.0],
            }],
            criteria: EngineeringCriteria::default(),
        }
    }

    pub fn multichip_pcb_scene() -> Self {
        let bodies = vec![
            BodyPart {
                name: "MultiLayer_Cu_PCB".into(),
                material: SolidMaterialId::PcbMultiLayerCu,
                mesh: TriMesh::box_solid([-0.055, -0.045, 0.0], [0.055, 0.045, 0.0024]),
                shape: VolumeShape::Box {
                    min: [-0.055, -0.045, 0.0],
                    max: [0.055, 0.045, 0.0024],
                },
                heat_power_w: 1.5,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "Main_SoC_Die".into(),
                material: SolidMaterialId::SiliconDie,
                mesh: TriMesh::box_solid([-0.012, -0.012, 0.0024], [0.012, 0.012, 0.0052]),
                shape: VolumeShape::Box {
                    min: [-0.012, -0.012, 0.0024],
                    max: [0.012, 0.012, 0.0052],
                },
                heat_power_w: 18.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "Copper_Heat_Spreader".into(),
                material: SolidMaterialId::CopperC10200,
                mesh: TriMesh::box_solid([-0.022, -0.022, 0.0052], [0.022, 0.022, 0.0080]),
                shape: VolumeShape::Box {
                    min: [-0.022, -0.022, 0.0052],
                    max: [0.022, 0.022, 0.0080],
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "VRM_MOSFET_Bank".into(),
                material: SolidMaterialId::SiliconCarbide,
                mesh: TriMesh::box_solid([-0.045, -0.028, 0.0024], [-0.032, 0.028, 0.0055]),
                shape: VolumeShape::Box {
                    min: [-0.045, -0.028, 0.0024],
                    max: [-0.032, 0.028, 0.0055],
                },
                heat_power_w: 8.5,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "DRAM_Package".into(),
                material: SolidMaterialId::AluminaCeramic,
                mesh: TriMesh::box_solid([0.028, -0.018, 0.0024], [0.044, 0.018, 0.0048]),
                shape: VolumeShape::Box {
                    min: [0.028, -0.018, 0.0024],
                    max: [0.044, 0.018, 0.0048],
                },
                heat_power_w: 3.2,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
        ];

        Self {
            title: "Multi-Chip 4-Layer PCB".into(),
            bodies,
            t_ambient_k: 298.15,
            h_conv_w_m2_k: 22.0,
            enable_radiation: true,
            insulate_bottom: false,
            grid_resolution: 40,
            transient_duration_s: 0.0,
            transient_dt_s: 2.0,
            initial_temperature_k: 298.15,
            default_contact_resistance_m2_k_w: 0.0,
            contact_interfaces: Vec::new(),
            face_bcs: Vec::new(),
            cfd: crate::cfd_channel::ChannelCfdConfig {
                t_inlet_k: 298.15,
                axis: crate::cfd_channel::CfdFlowAxis::PosX,
                ..Default::default()
            },
            probes: vec![
                ThermalProbe {
                    name: "TC1_SoC_Center".into(),
                    pos_m: [0.0, 0.0, 0.0038],
                },
                ThermalProbe {
                    name: "TC2_VRM_Bank".into(),
                    pos_m: [-0.038, 0.0, 0.004],
                },
            ],
            criteria: EngineeringCriteria::default(),
        }
    }

    /// Jet Engine High-Pressure Turbine (HPT) Blade Cooling Case Study:
    /// - Outer Ceramic Thermal Barrier Coating (`YszTbc`, `T_lim = 1400°C`)
    /// - Inner Twisted Cambered Superalloy Core (`Inconel718`, `T_lim = 980°C`)
    /// - Cooled Rotor Disk Root Platform (`Inconel718`, `-Z` sink at `460°C`)
    /// - Dual Internal Bleed-Air Cooling Channels (`480°C` / `495°C` compressor bleed air)
    /// - High-speed combustor hot gas environment (`1150°C`, `h = 1100 W/(m^2·K)`, `T^4` radiation)
    pub fn jet_turbine_blade_scene() -> Self {
        let bodies = vec![
            // Body 0 (outer shell): YSZ Ceramic Thermal Barrier Coating wrapping the airfoil
            BodyPart {
                name: "TBC_Ceramic_Outer_Coat".into(),
                material: SolidMaterialId::YszTbc,
                mesh: TriMesh::extruded_airfoil(0.048, 0.0155, 0.0062, 0.009, 0.070, 8.0, 24, 10),
                shape: VolumeShape::CustomMesh,
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            // Body 1 (nested inside TBC): Inconel 718 Nickel Superalloy Structural Airfoil Core
            BodyPart {
                name: "Airfoil_Core_Inconel718".into(),
                material: SolidMaterialId::Inconel718,
                mesh: TriMesh::extruded_airfoil(0.041, 0.0110, 0.0060, 0.009, 0.067, 8.0, 22, 10),
                shape: VolumeShape::CustomMesh,
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            // Body 2: Fir-Tree Blade Root & Shroud Platform anchored to Rotor Disk
            BodyPart {
                name: "Blade_Root_Platform".into(),
                material: SolidMaterialId::Inconel718,
                mesh: TriMesh::box_solid([-0.026, -0.011, 0.0], [0.026, 0.016, 0.009]),
                shape: VolumeShape::Box {
                    min: [-0.026, -0.011, 0.0],
                    max: [0.026, 0.016, 0.009],
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            // Body 3: Leading-Edge Internal Bleed-Air Cooling Passage (480 °C compressor bleed)
            BodyPart {
                name: "Cooling_Channel_Leading".into(),
                material: SolidMaterialId::Inconel718,
                mesh: TriMesh::cylinder_z([-0.010, 0.0028], 0.004, 0.061, 0.0, 0.0022, 16),
                shape: VolumeShape::CylinderZ {
                    center_xy: [-0.010, 0.0028],
                    z0: 0.004,
                    z1: 0.061,
                    r_inner: 0.0,
                    r_outer: 0.0022,
                },
                heat_power_w: 0.0,
                fixed_temperature_k: Some(753.15), // 480 °C bleed air wall
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            // Body 4: Mid-Chord Internal Serpentine Cooling Passage (495 °C bleed air)
            BodyPart {
                name: "Cooling_Channel_Mid".into(),
                material: SolidMaterialId::Inconel718,
                mesh: TriMesh::cylinder_z([0.000, 0.0042], 0.004, 0.061, 0.0, 0.0020, 16),
                shape: VolumeShape::CylinderZ {
                    center_xy: [0.000, 0.0042],
                    z0: 0.004,
                    z1: 0.061,
                    r_inner: 0.0,
                    r_outer: 0.0020,
                },
                heat_power_w: 0.0,
                fixed_temperature_k: Some(768.15), // 495 °C bleed air wall
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            // Body 5: Trailing-Edge Pin-Fin Bleed-Air Cooling Passage (510 °C bleed air)
            BodyPart {
                name: "Cooling_Channel_Trailing".into(),
                material: SolidMaterialId::Inconel718,
                mesh: TriMesh::cylinder_z([0.009, 0.0036], 0.004, 0.060, 0.0, 0.0014, 16),
                shape: VolumeShape::CylinderZ {
                    center_xy: [0.009, 0.0036],
                    z0: 0.004,
                    z1: 0.060,
                    r_inner: 0.0,
                    r_outer: 0.0014,
                },
                heat_power_w: 0.0,
                fixed_temperature_k: Some(783.15), // 510 °C trailing bleed air
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
        ];

        Self {
            title: "Jet Engine HPT Turbine Blade (Inconel 718 + YSZ TBC)".into(),
            bodies,
            t_ambient_k: 1333.15, // 1060 °C film-cooled combustor hot gas recovery temp
            h_conv_w_m2_k: 950.0, // High-speed turbine cascade convective coefficient
            enable_radiation: true,
            insulate_bottom: false,
            grid_resolution: 40,
            transient_duration_s: 0.0,
            transient_dt_s: 2.0,
            initial_temperature_k: 753.15,
            default_contact_resistance_m2_k_w: 0.0,
            contact_interfaces: vec![ContactInterface {
                body_a: "TBC_Ceramic_Outer_Coat".into(),
                body_b: "Airfoil_Core_Inconel718".into(),
                resistance_m2_k_w: 1.0e-4, // MCrAlY bond-coat + TGO thermal barrier resistance
            }],
            face_bcs: vec![
                FaceBoundaryPatch {
                    body_name: Some("Blade_Root_Platform".into()),
                    side: FaceSide::NegZ,
                    kind: FaceBoundaryKind::FixedTemp { t_k: 733.15 }, // 460 °C cooled rotor disk
                },
                FaceBoundaryPatch {
                    body_name: Some("TBC_Ceramic_Outer_Coat".into()),
                    side: FaceSide::NegX,
                    kind: FaceBoundaryKind::HeatFlux { q_w_m2: 120_000.0 }, // Leading-edge stagnation heating
                },
            ],
            cfd: crate::cfd_channel::ChannelCfdConfig {
                t_inlet_k: 1423.15,
                axis: crate::cfd_channel::CfdFlowAxis::PosX,
                ..Default::default()
            },
            probes: vec![
                ThermalProbe {
                    name: "TC1_TBC_LeadingEdge".into(),
                    pos_m: [-0.021, 0.001, 0.040],
                },
                ThermalProbe {
                    name: "TC2_Inconel_MidCore".into(),
                    pos_m: [-0.002, 0.003, 0.040],
                },
                ThermalProbe {
                    name: "TC3_TrailingEdge".into(),
                    pos_m: [0.017, 0.001, 0.040],
                },
                ThermalProbe {
                    name: "TC4_Blade_Root".into(),
                    pos_m: [0.0, 0.002, 0.005],
                },
            ],
            criteria: EngineeringCriteria::default(),
        }
    }

    /// Sealed Fanless GaN Fast Charger / Plastic Adapter (25 W):
    /// Models internal heat spreading from a SiC/GaN power IC and transformer
    /// through a thermal pad to a sealed ABS plastic enclosure for touch-safety evaluation.
    pub fn sealed_charger_scene() -> Self {
        let mut bodies = vec![
            BodyPart {
                name: "Case_Bottom_ABS".into(),
                material: SolidMaterialId::AbsPlastic,
                mesh: TriMesh::box_solid([-0.034, -0.024, 0.0], [0.034, 0.024, 0.0025]),
                shape: VolumeShape::Box {
                    min: [-0.034, -0.024, 0.0],
                    max: [0.034, 0.024, 0.0025],
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "Case_Top_ABS".into(),
                material: SolidMaterialId::AbsPlastic,
                mesh: TriMesh::box_solid([-0.034, -0.024, 0.0275], [0.034, 0.024, 0.030]),
                shape: VolumeShape::Box {
                    min: [-0.034, -0.024, 0.0275],
                    max: [0.034, 0.024, 0.030],
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "Case_Wall_Left_ABS".into(),
                material: SolidMaterialId::AbsPlastic,
                mesh: TriMesh::box_solid([-0.034, -0.024, 0.0025], [-0.0315, 0.024, 0.0275]),
                shape: VolumeShape::Box {
                    min: [-0.034, -0.024, 0.0025],
                    max: [-0.0315, 0.024, 0.0275],
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "Case_Wall_Right_ABS".into(),
                material: SolidMaterialId::AbsPlastic,
                mesh: TriMesh::box_solid([0.0315, -0.024, 0.0025], [0.034, 0.024, 0.0275]),
                shape: VolumeShape::Box {
                    min: [0.0315, -0.024, 0.0025],
                    max: [0.034, 0.024, 0.0275],
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "Case_Wall_Front_ABS".into(),
                material: SolidMaterialId::AbsPlastic,
                mesh: TriMesh::box_solid([-0.0315, -0.024, 0.0025], [0.0315, -0.0215, 0.0275]),
                shape: VolumeShape::Box {
                    min: [-0.0315, -0.024, 0.0025],
                    max: [0.0315, -0.0215, 0.0275],
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "Case_Wall_Back_ABS".into(),
                material: SolidMaterialId::AbsPlastic,
                mesh: TriMesh::box_solid([-0.0315, 0.0215, 0.0025], [0.0315, 0.024, 0.0275]),
                shape: VolumeShape::Box {
                    min: [-0.0315, 0.0215, 0.0025],
                    max: [0.0315, 0.024, 0.0275],
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "TIM_Bottom_Potting".into(),
                material: SolidMaterialId::ThermalPasteTim,
                mesh: TriMesh::box_solid([-0.030, -0.020, 0.0025], [0.030, 0.020, 0.0055]),
                shape: VolumeShape::Box {
                    min: [-0.030, -0.020, 0.0025],
                    max: [0.030, 0.020, 0.0055],
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "Main_PCB".into(),
                material: SolidMaterialId::PcbMultiLayerCu,
                mesh: TriMesh::box_solid([-0.030, -0.020, 0.0055], [0.030, 0.020, 0.0075]),
                shape: VolumeShape::Box {
                    min: [-0.030, -0.020, 0.0055],
                    max: [0.030, 0.020, 0.0075],
                },
                heat_power_w: 2.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "GaN_Power_IC".into(),
                material: SolidMaterialId::SiliconCarbide,
                mesh: TriMesh::box_solid([-0.018, -0.008, 0.0075], [-0.006, 0.004, 0.011]),
                shape: VolumeShape::Box {
                    min: [-0.018, -0.008, 0.0075],
                    max: [-0.006, 0.004, 0.011],
                },
                heat_power_w: 14.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "Transformer_Core".into(),
                material: SolidMaterialId::AluminaCeramic,
                mesh: TriMesh::box_solid([0.003, -0.012, 0.0075], [0.023, 0.012, 0.0225]),
                shape: VolumeShape::Box {
                    min: [0.003, -0.012, 0.0075],
                    max: [0.023, 0.012, 0.0225],
                },
                heat_power_w: 9.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "TIM_Top_Pad".into(),
                material: SolidMaterialId::ThermalPasteTim,
                mesh: TriMesh::box_solid([-0.020, -0.013, 0.0225], [0.024, 0.013, 0.0275]),
                shape: VolumeShape::Box {
                    min: [-0.020, -0.013, 0.0225],
                    max: [0.024, 0.013, 0.0275],
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "TIM_GaN_Bridge".into(),
                material: SolidMaterialId::ThermalPasteTim,
                mesh: TriMesh::box_solid([-0.020, -0.010, 0.011], [-0.004, 0.006, 0.0225]),
                shape: VolumeShape::Box {
                    min: [-0.020, -0.010, 0.011],
                    max: [-0.004, 0.006, 0.0225],
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
        ];
        // Add aluminum internal spreader plate just beneath top TIM for realistic heat distribution
        bodies.push(BodyPart {
            name: "Internal_Spreader_Al".into(),
            material: SolidMaterialId::Aluminum6063,
            mesh: TriMesh::box_solid([-0.028, -0.018, 0.0255], [0.028, 0.018, 0.0275]),
            shape: VolumeShape::Box {
                min: [-0.028, -0.018, 0.0255],
                max: [0.028, 0.018, 0.0275],
            },
            heat_power_w: 0.0,
            fixed_temperature_k: None,
            custom_material: None,
            load_profile: HeatLoadProfile::Constant,
        });

        Self {
            title: "Sealed GaN Fast Charger Adapter (25W)".into(),
            bodies,
            t_ambient_k: 298.15,
            h_conv_w_m2_k: 12.0,
            enable_radiation: true,
            insulate_bottom: false,
            grid_resolution: 32,
            transient_duration_s: 0.0,
            transient_dt_s: 5.0,
            initial_temperature_k: 298.15,
            default_contact_resistance_m2_k_w: 4.0e-5,
            contact_interfaces: Vec::new(),
            face_bcs: Vec::new(),
            cfd: crate::cfd_channel::ChannelCfdConfig {
                t_inlet_k: 298.15,
                axis: crate::cfd_channel::CfdFlowAxis::PosX,
                ..Default::default()
            },
            probes: vec![
                ThermalProbe {
                    name: "TC1_GaN_IC".into(),
                    pos_m: [-0.012, -0.002, 0.009],
                },
                ThermalProbe {
                    name: "TC2_Transformer".into(),
                    pos_m: [0.013, 0.0, 0.015],
                },
                ThermalProbe {
                    name: "TC3_Case_Top".into(),
                    pos_m: [0.0, 0.0, 0.029],
                },
            ],
            criteria: EngineeringCriteria {
                target_max_temp_c: Some(85.0),
                ..Default::default()
            },
        }
    }

    /// High-Power Outdoor LED Floodlight Heatsink Module (45 W):
    /// Models a central LED array on an aluminum MCPCB bonded to a cylindrical finned heatsink.
    pub fn led_lamp_scene() -> Self {
        let mut bodies = vec![
            BodyPart {
                name: "LED_Array_Die".into(),
                material: SolidMaterialId::SiliconDie,
                mesh: TriMesh::box_solid([-0.018, -0.018, 0.0], [0.018, 0.018, 0.002]),
                shape: VolumeShape::Box {
                    min: [-0.018, -0.018, 0.0],
                    max: [0.018, 0.018, 0.002],
                },
                heat_power_w: 45.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "MCPCB_Plate".into(),
                material: SolidMaterialId::Aluminum6061,
                mesh: TriMesh::box_solid([-0.044, -0.044, 0.002], [0.044, 0.044, 0.0045]),
                shape: VolumeShape::Box {
                    min: [-0.044, -0.044, 0.002],
                    max: [0.044, 0.044, 0.0045],
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "TIM_Grease".into(),
                material: SolidMaterialId::ThermalPasteTim,
                mesh: TriMesh::box_solid([-0.044, -0.044, 0.0045], [0.044, 0.044, 0.0055]),
                shape: VolumeShape::Box {
                    min: [-0.044, -0.044, 0.0045],
                    max: [0.044, 0.044, 0.0055],
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "Heatsink_Base_Al".into(),
                material: SolidMaterialId::Aluminum6063,
                mesh: TriMesh::cylinder_z([0.0, 0.0], 0.0055, 0.014, 0.0, 0.060, 28),
                shape: VolumeShape::CylinderZ {
                    center_xy: [0.0, 0.0],
                    z0: 0.0055,
                    z1: 0.014,
                    r_inner: 0.0,
                    r_outer: 0.060,
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
        ];

        let fin_count = 7usize;
        let fin_t = 0.004_f32;
        for i in 0..fin_count {
            let frac = i as f32 / (fin_count - 1) as f32;
            let yc = -0.046 + frac * 0.092;
            let half_x = (0.058_f32 * 0.058_f32 - yc * yc).max(0.0004).sqrt();
            let mn = [-half_x, yc - fin_t * 0.5, 0.014];
            let mx = [half_x, yc + fin_t * 0.5, 0.048];
            bodies.push(BodyPart {
                name: format!("Heatsink_Fin_{}", i + 1),
                material: SolidMaterialId::Aluminum6063,
                mesh: TriMesh::box_solid(mn, mx),
                shape: VolumeShape::Box { min: mn, max: mx },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            });
        }

        Self {
            title: "High-Power LED Floodlight Heatsink (45W)".into(),
            bodies,
            t_ambient_k: 303.15, // 30 °C outdoor ambient
            h_conv_w_m2_k: 18.0, // Outdoor natural/breeze convection
            enable_radiation: true,
            insulate_bottom: false,
            grid_resolution: 32,
            transient_duration_s: 0.0,
            transient_dt_s: 5.0,
            initial_temperature_k: 303.15,
            default_contact_resistance_m2_k_w: 2.5e-5,
            contact_interfaces: Vec::new(),
            face_bcs: Vec::new(),
            cfd: crate::cfd_channel::ChannelCfdConfig {
                t_inlet_k: 303.15,
                axis: crate::cfd_channel::CfdFlowAxis::PosX,
                ..Default::default()
            },
            probes: vec![
                ThermalProbe {
                    name: "TC1_LED_Junction".into(),
                    pos_m: [0.0, 0.0, 0.001],
                },
                ThermalProbe {
                    name: "TC2_MCPCB_Edge".into(),
                    pos_m: [0.036, 0.0, 0.003],
                },
                ThermalProbe {
                    name: "TC3_Fin_Tip".into(),
                    pos_m: [0.0, 0.0, 0.045],
                },
            ],
            criteria: EngineeringCriteria {
                target_max_temp_c: Some(85.0),
                ..Default::default()
            },
        }
    }

    /// Slim Laptop / Mini-PC Heat-Pipe Cooler (45 W):
    /// Models an APU die coupled via a copper cold block and dual high-conductivity
    /// copper heat pipes to a remote aluminum fin stack under blower airflow.
    pub fn laptop_heatpipe_scene() -> Self {
        let mut bodies = vec![
            BodyPart {
                name: "APU_Die".into(),
                material: SolidMaterialId::SiliconDie,
                mesh: TriMesh::box_solid([-0.042, -0.010, 0.0], [-0.022, 0.010, 0.0018]),
                shape: VolumeShape::Box {
                    min: [-0.042, -0.010, 0.0],
                    max: [-0.022, 0.010, 0.0018],
                },
                heat_power_w: 45.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "TIM_Paste".into(),
                material: SolidMaterialId::ThermalPasteTim,
                mesh: TriMesh::box_solid([-0.042, -0.010, 0.0018], [-0.022, 0.010, 0.0028]),
                shape: VolumeShape::Box {
                    min: [-0.042, -0.010, 0.0018],
                    max: [-0.022, 0.010, 0.0028],
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "Copper_Cold_Block".into(),
                material: SolidMaterialId::CopperC10200,
                mesh: TriMesh::box_solid([-0.052, -0.020, 0.0028], [-0.012, 0.020, 0.0068]),
                shape: VolumeShape::Box {
                    min: [-0.052, -0.020, 0.0028],
                    max: [-0.012, 0.020, 0.0068],
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "HeatPipe_Upper".into(),
                material: SolidMaterialId::CopperHeatPipe,
                mesh: TriMesh::box_solid([-0.046, 0.004, 0.0068], [0.064, 0.012, 0.0108]),
                shape: VolumeShape::Box {
                    min: [-0.046, 0.004, 0.0068],
                    max: [0.064, 0.012, 0.0108],
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "HeatPipe_Lower".into(),
                material: SolidMaterialId::CopperHeatPipe,
                mesh: TriMesh::box_solid([-0.046, -0.012, 0.0068], [0.064, -0.004, 0.0108]),
                shape: VolumeShape::Box {
                    min: [-0.046, -0.012, 0.0068],
                    max: [0.064, -0.004, 0.0108],
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
        ];

        let fin_count = 9usize;
        let fin_t = 0.0022_f32;
        for i in 0..fin_count {
            let frac = i as f32 / (fin_count - 1) as f32;
            let yc = -0.022 + frac * 0.044;
            let mn = [0.016, yc - fin_t * 0.5, 0.0025];
            let mx = [0.066, yc + fin_t * 0.5, 0.0205];
            bodies.push(BodyPart {
                name: format!("Remote_Fin_{}", i + 1),
                material: SolidMaterialId::Aluminum6063,
                mesh: TriMesh::box_solid(mn, mx),
                shape: VolumeShape::Box { min: mn, max: mx },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            });
        }

        Self {
            title: "Laptop / Mini-PC Heat-Pipe Cooler (45W)".into(),
            bodies,
            t_ambient_k: 298.15,
            h_conv_w_m2_k: 65.0, // Slim blower airflow across remote fin stack
            enable_radiation: false,
            insulate_bottom: true,
            grid_resolution: 34,
            transient_duration_s: 0.0,
            transient_dt_s: 2.0,
            initial_temperature_k: 298.15,
            default_contact_resistance_m2_k_w: 2.0e-5,
            contact_interfaces: Vec::new(),
            face_bcs: Vec::new(),
            cfd: crate::cfd_channel::ChannelCfdConfig {
                t_inlet_k: 298.15,
                axis: crate::cfd_channel::CfdFlowAxis::PosX,
                ..Default::default()
            },
            probes: vec![
                ThermalProbe {
                    name: "TC1_APU_Die".into(),
                    pos_m: [-0.032, 0.0, 0.001],
                },
                ThermalProbe {
                    name: "TC2_HeatPipe_Mid".into(),
                    pos_m: [0.005, 0.008, 0.0088],
                },
                ThermalProbe {
                    name: "TC3_Fin_Exhaust".into(),
                    pos_m: [0.056, 0.0, 0.012],
                },
            ],
            criteria: EngineeringCriteria {
                target_max_temp_c: Some(85.0),
                ..Default::default()
            },
        }
    }

    /// Motor Driver Industrial Aluminum Enclosure (60 W):
    /// Models dual SiC MOSFET banks bolted to a ribbed aluminum chassis housing with PCB.
    pub fn motor_driver_scene() -> Self {
        let mut bodies = vec![
            BodyPart {
                name: "Enclosure_Base_Al".into(),
                material: SolidMaterialId::Aluminum6063,
                mesh: TriMesh::box_solid([-0.070, -0.048, 0.0], [0.070, 0.048, 0.006]),
                shape: VolumeShape::Box {
                    min: [-0.070, -0.048, 0.0],
                    max: [0.070, 0.048, 0.006],
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "Enclosure_Wall_Left".into(),
                material: SolidMaterialId::Aluminum6063,
                mesh: TriMesh::box_solid([-0.070, -0.048, 0.006], [-0.065, 0.048, 0.038]),
                shape: VolumeShape::Box {
                    min: [-0.070, -0.048, 0.006],
                    max: [-0.065, 0.048, 0.038],
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "Enclosure_Wall_Right".into(),
                material: SolidMaterialId::Aluminum6063,
                mesh: TriMesh::box_solid([0.065, -0.048, 0.006], [0.070, 0.048, 0.038]),
                shape: VolumeShape::Box {
                    min: [0.065, -0.048, 0.006],
                    max: [0.070, 0.048, 0.038],
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "Enclosure_Top_Lid".into(),
                material: SolidMaterialId::Aluminum6063,
                mesh: TriMesh::box_solid([-0.070, -0.048, 0.038], [0.070, 0.048, 0.042]),
                shape: VolumeShape::Box {
                    min: [-0.070, -0.048, 0.038],
                    max: [0.070, 0.048, 0.042],
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "Power_PCB".into(),
                material: SolidMaterialId::PcbMultiLayerCu,
                mesh: TriMesh::box_solid([-0.060, -0.038, 0.011], [0.060, 0.038, 0.0135]),
                shape: VolumeShape::Box {
                    min: [-0.060, -0.038, 0.011],
                    max: [0.060, 0.038, 0.0135],
                },
                heat_power_w: 8.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "TIM_Mount_Pad_A".into(),
                material: SolidMaterialId::ThermalPasteTim,
                mesh: TriMesh::box_solid([-0.044, -0.018, 0.006], [-0.012, 0.018, 0.0075]),
                shape: VolumeShape::Box {
                    min: [-0.044, -0.018, 0.006],
                    max: [-0.012, 0.018, 0.0075],
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "MOSFET_Bank_A".into(),
                material: SolidMaterialId::SiliconCarbide,
                mesh: TriMesh::box_solid([-0.042, -0.015, 0.0075], [-0.014, 0.015, 0.011]),
                shape: VolumeShape::Box {
                    min: [-0.042, -0.015, 0.0075],
                    max: [-0.014, 0.015, 0.011],
                },
                heat_power_w: 26.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "TIM_Mount_Pad_B".into(),
                material: SolidMaterialId::ThermalPasteTim,
                mesh: TriMesh::box_solid([0.012, -0.018, 0.006], [0.044, 0.018, 0.0075]),
                shape: VolumeShape::Box {
                    min: [0.012, -0.018, 0.006],
                    max: [0.044, 0.018, 0.0075],
                },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
            BodyPart {
                name: "MOSFET_Bank_B".into(),
                material: SolidMaterialId::SiliconCarbide,
                mesh: TriMesh::box_solid([0.014, -0.015, 0.0075], [0.042, 0.015, 0.011]),
                shape: VolumeShape::Box {
                    min: [0.014, -0.015, 0.0075],
                    max: [0.042, 0.015, 0.011],
                },
                heat_power_w: 26.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            },
        ];

        for i in 0..6 {
            let yc = -0.040 + i as f32 * 0.016;
            let mn = [-0.068, yc - 0.0022, 0.042];
            let mx = [0.068, yc + 0.0022, 0.056];
            bodies.push(BodyPart {
                name: format!("Chassis_Rib_{}", i + 1),
                material: SolidMaterialId::Aluminum6063,
                mesh: TriMesh::box_solid(mn, mx),
                shape: VolumeShape::Box { min: mn, max: mx },
                heat_power_w: 0.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            });
        }

        Self {
            title: "Motor Driver Industrial Enclosure (60W)".into(),
            bodies,
            t_ambient_k: 308.15, // 35 °C factory panel ambient
            h_conv_w_m2_k: 20.0,
            enable_radiation: true,
            insulate_bottom: false,
            grid_resolution: 34,
            transient_duration_s: 0.0,
            transient_dt_s: 5.0,
            initial_temperature_k: 308.15,
            default_contact_resistance_m2_k_w: 3.0e-5,
            contact_interfaces: Vec::new(),
            face_bcs: Vec::new(),
            cfd: crate::cfd_channel::ChannelCfdConfig {
                t_inlet_k: 308.15,
                axis: crate::cfd_channel::CfdFlowAxis::PosX,
                ..Default::default()
            },
            probes: vec![
                ThermalProbe {
                    name: "TC1_MOSFET_A".into(),
                    pos_m: [-0.028, 0.0, 0.009],
                },
                ThermalProbe {
                    name: "TC2_MOSFET_B".into(),
                    pos_m: [0.028, 0.0, 0.009],
                },
                ThermalProbe {
                    name: "TC3_Chassis_Rib".into(),
                    pos_m: [0.0, 0.008, 0.052],
                },
            ],
            criteria: EngineeringCriteria {
                target_max_temp_c: Some(90.0),
                ..Default::default()
            },
        }
    }

    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let mut mn = Vec3::splat(f32::INFINITY);
        let mut mx = Vec3::splat(f32::NEG_INFINITY);
        // A body without vertices has no extent and must not pull the bounds to the origin.
        let solid = |b: &&BodyPart| !b.mesh.positions.is_empty();
        if !self.bodies.iter().any(|b| solid(&b)) {
            return ([-0.05; 3], [0.05; 3]);
        }
        for b in self.bodies.iter().filter(solid) {
            let (b0, b1) = b.mesh.bounds();
            mn = mn.min(Vec3::from_array(b0));
            mx = mx.max(Vec3::from_array(b1));
        }
        (mn.to_array(), mx.to_array())
    }
}

/// Multi-body CAD assembly import result (supports `.stl`, `.obj`, `.step`/`.stp`, `.iges`/`.igs`).
#[derive(Clone, Debug)]
pub struct CadAssemblyImportResult {
    pub format: crate::cad_step_iges::CadFormat,
    pub solids: Vec<crate::cad_step_iges::ImportedCadSolid>,
    pub applied_unit: CadLengthUnit,
    pub scale_factor: f32,
    pub raw_max_dim: f32,
    pub entity_count: usize,
}

/// Parses `.obj`, ASCII/Binary `.stl`, ISO-10303 `.step`/`.stp`, or `.iges`/`.igs` into one or more
/// named solid meshes, applying either explicit or auto-detected (metadata + bounding-box) length units.
pub fn import_cad_assembly_with_unit(
    path: &Path,
    unit: CadLengthUnit,
) -> anyhow::Result<CadAssemblyImportResult> {
    let bytes = std::fs::read(path)?;
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("ImportedPart")
        .to_string();

    let mut parsed = match ext.as_str() {
        "obj" => crate::cad_step_iges::ParsedCadAssembly {
            format: crate::cad_step_iges::CadFormat::Obj,
            detected_unit: None,
            solids: parse_obj_objects(&String::from_utf8_lossy(&bytes), &stem)?,
            entity_count: 1,
        },
        "stl" => crate::cad_step_iges::ParsedCadAssembly {
            format: crate::cad_step_iges::CadFormat::Stl,
            detected_unit: None,
            solids: vec![crate::cad_step_iges::ImportedCadSolid {
                name: stem,
                mesh: parse_stl(&bytes)?,
            }],
            entity_count: 1,
        },
        "step" | "stp" => crate::cad_step_iges::parse_step(&String::from_utf8_lossy(&bytes))?,
        "iges" | "igs" => crate::cad_step_iges::parse_iges(&String::from_utf8_lossy(&bytes))?,
        _ => anyhow::bail!(
            "지원하지 않는 CAD/메쉬 포맷입니다 (.stl, .obj, .step/.stp, .iges/.igs 지원): {}",
            path.display()
        ),
    };
    if matches!(ext.as_str(), "obj") {
        parsed.entity_count = parsed.solids.len();
    }
    for s in &parsed.solids {
        if s.mesh.positions.iter().flatten().any(|v| !v.is_finite()) {
            anyhow::bail!(
                "'{}' 형상에 유효하지 않은 좌표(NaN/무한대)가 있습니다 / Non-finite coordinates in '{}'",
                s.name,
                s.name
            );
        }
    }

    let mut mn = Vec3::splat(f32::INFINITY);
    let mut mx = Vec3::splat(f32::NEG_INFINITY);
    for s in &parsed.solids {
        let (b0, b1) = s.mesh.bounds();
        mn = mn.min(Vec3::from_array(b0));
        mx = mx.max(Vec3::from_array(b1));
    }
    let raw_max_dim = (mx.x - mn.x).max(mx.y - mn.y).max(mx.z - mn.z).max(0.0);

    let (applied_unit, scale_factor) = match unit {
        CadLengthUnit::Meters => (CadLengthUnit::Meters, 1.0_f32),
        CadLengthUnit::Millimeters => (CadLengthUnit::Millimeters, 0.001_f32),
        CadLengthUnit::Inches => (CadLengthUnit::Inches, 0.0254_f32),
        CadLengthUnit::AutoDetect => match parsed.detected_unit {
            Some(CadLengthUnit::Millimeters) => (CadLengthUnit::Millimeters, 0.001_f32),
            Some(CadLengthUnit::Inches) => (CadLengthUnit::Inches, 0.0254_f32),
            Some(CadLengthUnit::Meters) => (CadLengthUnit::Meters, 1.0_f32),
            _ => {
                if raw_max_dim > 5.0 {
                    // Most mechanical CAD tools export in millimetres (e.g. 80 mm heatsink -> 80.0)
                    (CadLengthUnit::Millimeters, 0.001_f32)
                } else {
                    (CadLengthUnit::Meters, 1.0_f32)
                }
            }
        },
    };

    if (scale_factor - 1.0).abs() > 1e-6 {
        for s in &mut parsed.solids {
            for p in &mut s.mesh.positions {
                p[0] *= scale_factor;
                p[1] *= scale_factor;
                p[2] *= scale_factor;
            }
        }
    }

    Ok(CadAssemblyImportResult {
        format: parsed.format,
        solids: parsed.solids,
        applied_unit,
        scale_factor,
        raw_max_dim,
        entity_count: parsed.entity_count,
    })
}

/// Parses `.obj`, `.stl`, `.step`/`.stp`, or `.iges`/`.igs` into a combined `TriMesh` with unit scaling.
pub fn import_cad_mesh_with_unit(
    path: &Path,
    unit: CadLengthUnit,
) -> anyhow::Result<CadImportResult> {
    let asm = import_cad_assembly_with_unit(path, unit)?;
    let mut combined = TriMesh::new();
    for s in &asm.solids {
        combined.append(&s.mesh);
    }
    Ok(CadImportResult {
        mesh: combined,
        applied_unit: asm.applied_unit,
        scale_factor: asm.scale_factor,
        raw_max_dim: asm.raw_max_dim,
    })
}

/// Parses `.obj`, `.stl`, `.step`/`.stp`, or `.iges`/`.igs` (auto-detecting embedded CAD unit or mm vs m).
pub fn import_cad_mesh(path: &Path) -> anyhow::Result<TriMesh> {
    Ok(import_cad_mesh_with_unit(path, CadLengthUnit::AutoDetect)?.mesh)
}

/// Parses an OBJ file into one mesh.
pub fn parse_obj(text: &str) -> anyhow::Result<TriMesh> {
    let mut mesh = TriMesh::new();
    for solid in parse_obj_objects(text, "")? {
        mesh.append(&solid.mesh);
    }
    Ok(mesh)
}

/// Parses an OBJ file into one solid per `o` statement. Groups (`g`) are not split: exporters also
/// use them for the individual faces of a single solid.
fn parse_obj_objects(
    text: &str,
    default_name: &str,
) -> anyhow::Result<Vec<crate::cad_step_iges::ImportedCadSolid>> {
    let mut points: Vec<[f32; 3]> = Vec::new();
    let mut objects: Vec<(String, Vec<[u32; 3]>)> = vec![(default_name.to_string(), Vec::new())];

    for (line_no, line) in text.lines().enumerate() {
        let mut tokens = line.split_whitespace();
        match tokens.next() {
            Some("v") => {
                let mut it = tokens.map_while(|t| t.parse::<f32>().ok());
                match (it.next(), it.next(), it.next()) {
                    (Some(x), Some(y), Some(z)) => points.push([x, y, z]),
                    // Skipping the vertex would shift every index after it.
                    _ => anyhow::bail!(
                        "OBJ {}번째 줄의 정점 좌표를 읽을 수 없습니다 / Invalid vertex on OBJ line {}",
                        line_no + 1,
                        line_no + 1
                    ),
                }
            }
            Some("f") => {
                let corners: Option<Vec<u32>> = tokens
                    .take_while(|t| !t.starts_with('#'))
                    .map(|t| {
                        let index: i64 = t.split('/').next()?.parse().ok()?;
                        let resolved = match index {
                            1.. => index - 1,
                            0 => return None,
                            _ => points.len() as i64 + index,
                        };
                        (0..points.len() as i64)
                            .contains(&resolved)
                            .then_some(resolved as u32)
                    })
                    .collect();
                let Some(c) = corners else {
                    anyhow::bail!(
                        "OBJ {}번째 줄의 면이 없는 정점을 참조합니다 / Invalid vertex index on OBJ line {}",
                        line_no + 1,
                        line_no + 1
                    );
                };
                if let Some((_, triangles)) = objects.last_mut() {
                    triangles.extend((2..c.len()).map(|k| [c[0], c[k - 1], c[k]]));
                }
            }
            Some("o") => {
                let name = line.trim()[1..].trim();
                let name = if name.is_empty() { default_name } else { name };
                objects.push((name.to_string(), Vec::new()));
            }
            _ => {}
        }
    }

    let solids: Vec<_> = objects
        .into_iter()
        .filter(|(_, triangles)| !triangles.is_empty())
        .map(|(name, triangles)| {
            // Vertices are shared by the whole file; keep only the ones this object uses.
            let mut local = std::collections::HashMap::new();
            let mut mesh = TriMesh::new();
            for t in triangles {
                mesh.indices.push(t.map(|v| {
                    *local.entry(v).or_insert_with(|| {
                        mesh.positions.push(points[v as usize]);
                        mesh.positions.len() as u32 - 1
                    })
                }));
            }
            mesh.recompute_normals();
            crate::cad_step_iges::ImportedCadSolid { name, mesh }
        })
        .collect();
    if solids.is_empty() {
        anyhow::bail!("OBJ 파일에 유효한 삼각형 메쉬가 없습니다");
    }
    Ok(solids)
}

pub fn parse_stl(bytes: &[u8]) -> anyhow::Result<TriMesh> {
    let mut mesh = TriMesh::new();
    // Triangle normals follow from the winding; the ones stored in the file are often zero.
    let mut push_triangle = |v: [[f32; 3]; 3]| {
        let b = mesh.positions.len() as u32;
        mesh.positions.extend_from_slice(&v);
        mesh.indices.push([b, b + 1, b + 2]);
    };

    // Binary: 80-byte header, u32 triangle count, 50 bytes per triangle. Some exporters append
    // extra bytes. In an ASCII file these four bytes are text and give an impossibly large count.
    let binary_count = bytes
        .get(80..84)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
        .filter(|&n| n > 0 && n <= (bytes.len() - 84) / 50);
    if let Some(count) = binary_count {
        for record in bytes[84..].as_chunks::<50>().0.iter().take(count) {
            let f = |k: usize| {
                let o = k * 4;
                f32::from_le_bytes([record[o], record[o + 1], record[o + 2], record[o + 3]])
            };
            push_triangle([3, 6, 9].map(|k| [f(k), f(k + 1), f(k + 2)]));
        }
    } else {
        let mut corners: Vec<[f32; 3]> = Vec::with_capacity(3);
        for line in String::from_utf8_lossy(bytes).lines() {
            let mut tokens = line.split_whitespace();
            let Some(keyword) = tokens.next() else {
                continue;
            };
            if keyword.eq_ignore_ascii_case("vertex") {
                let mut it = tokens.map_while(|t| t.parse::<f32>().ok());
                if let (Some(x), Some(y), Some(z)) = (it.next(), it.next(), it.next()) {
                    corners.push([x, y, z]);
                }
            } else if keyword.eq_ignore_ascii_case("endloop") {
                // A damaged facet must not shift the vertices of the ones after it.
                if let [a, b, c] = corners[..] {
                    push_triangle([a, b, c]);
                }
                corners.clear();
            }
        }
    }
    if mesh.indices.is_empty() {
        anyhow::bail!("STL 파일에서 삼각형을 읽을 수 없습니다");
    }
    mesh.recompute_normals();
    Ok(mesh)
}

/// Exports a solved thermal mesh as Wavefront `.obj` with per-vertex RGB colors (`v x y z r g b`) + temperature comments.
pub fn export_thermal_obj(
    path: &Path,
    mesh: &TriMesh,
    colors_rgb: &[[f32; 3]],
    temps_k: &[f32],
) -> anyhow::Result<()> {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(mesh.positions.len() * 64 + mesh.indices.len() * 32);
    writeln!(
        out,
        "# KThermo Thermal Export (Kreate compatible OBJ with vertex RGB)"
    )?;
    for (i, pos) in mesh.positions.iter().enumerate() {
        let c = colors_rgb.get(i).copied().unwrap_or([0.8, 0.8, 0.8]);
        let tk = temps_k.get(i).copied().unwrap_or(298.15);
        writeln!(
            out,
            "v {} {} {} {:.4} {:.4} {:.4} # {:.2}C",
            pos[0],
            pos[1],
            pos[2],
            c[0],
            c[1],
            c[2],
            tk - 273.15
        )?;
    }
    let has_normals = mesh.normals.len() == mesh.positions.len();
    if has_normals {
        for n in &mesh.normals {
            writeln!(out, "vn {:.6} {:.6} {:.6}", n[0], n[1], n[2])?;
        }
    }
    for &[a, b, c] in &mesh.indices {
        let (i0, i1, i2) = (a + 1, b + 1, c + 1);
        if has_normals {
            writeln!(out, "f {i0}//{i0} {i1}//{i1} {i2}//{i2}")?;
        } else {
            writeln!(out, "f {i0} {i1} {i2}")?;
        }
    }
    std::fs::write(path, out)?;
    Ok(())
}

/// KThermo is Z-up and glTF is Y-up. Viewers and Kreate convert back on import, so coordinates that
/// are written unchanged end up lying on their side.
fn to_gltf_axes([x, y, z]: [f32; 3]) -> [f32; 3] {
    [x, z, -y]
}

/// Exact sRGB decoding, as glTF vertex colours are linear.
fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Exports a self-contained Binary glTF 2.0 (`.glb`) with `POSITION`, `NORMAL`, `COLOR_0` (thermal colormap) and `INDICES`,
/// directly openable in **Kreate**, Blender, Three.js, and Windows/macOS viewers!
pub fn export_thermal_glb(
    path: &Path,
    mesh: &TriMesh,
    colors_rgb: &[[f32; 3]],
) -> anyhow::Result<()> {
    if mesh.positions.is_empty() || mesh.indices.is_empty() {
        anyhow::bail!("내보낼 메쉬가 비어 있습니다");
    }
    let v_count = mesh.positions.len();
    let i_count = mesh.indices.len() * 3;
    let positions: Vec<[f32; 3]> = mesh.positions.iter().map(|&p| to_gltf_axes(p)).collect();
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for p in &positions {
        for a in 0..3 {
            min_p[a] = min_p[a].min(p[a]);
            max_p[a] = max_p[a].max(p[a]);
        }
    }

    let mut bin: Vec<u8> = Vec::new();
    // 0: POSITION (VEC3 f32)
    let pos_offset = bin.len();
    for p in &positions {
        for &c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let pos_len = bin.len() - pos_offset;

    // 1: NORMAL (VEC3 f32)
    let nrm_offset = bin.len();
    for i in 0..v_count {
        // glTF requires unit normals.
        let n = mesh.normals.get(i).map_or(Vec3::Z, |&n| {
            Vec3::from_array(n).try_normalize().unwrap_or(Vec3::Z)
        });
        for c in to_gltf_axes(n.to_array()) {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let nrm_len = bin.len() - nrm_offset;

    // 2: COLOR_0 (VEC4 f32 linear RGBA)
    let col_offset = bin.len();
    for i in 0..v_count {
        let srgb = colors_rgb.get(i).copied().unwrap_or([0.8, 0.8, 0.8]);
        let lin = [
            srgb_to_linear(srgb[0]),
            srgb_to_linear(srgb[1]),
            srgb_to_linear(srgb[2]),
            1.0_f32,
        ];
        for &c in &lin {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let col_len = bin.len() - col_offset;

    // 3: INDICES (SCALAR u32)
    let idx_offset = bin.len();
    for tri in &mesh.indices {
        for &ix in tri {
            bin.extend_from_slice(&ix.to_le_bytes());
        }
    }
    let idx_len = bin.len() - idx_offset;
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }

    let gltf_json = serde_json::json!({
        "asset": { "version": "2.0", "generator": concat!("KThermo ", env!("CARGO_PKG_VERSION")) },
        "scene": 0,
        "scenes": [{ "name": "KThermo_Result", "nodes": [0] }],
        "nodes": [{ "name": "ThermalFieldMesh", "mesh": 0 }],
        "materials": [{
            "name": "ThermalColormap",
            "doubleSided": true,
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.08,
                "roughnessFactor": 0.42
            }
        }],
        "meshes": [{
            "name": "ThermalFieldMesh",
            "primitives": [{
                "attributes": { "POSITION": 0, "NORMAL": 1, "COLOR_0": 2 },
                "indices": 3,
                "material": 0
            }]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_offset, "byteLength": pos_len, "target": 34962 },
            { "buffer": 0, "byteOffset": nrm_offset, "byteLength": nrm_len, "target": 34962 },
            { "buffer": 0, "byteOffset": col_offset, "byteLength": col_len, "target": 34962 },
            { "buffer": 0, "byteOffset": idx_offset, "byteLength": idx_len, "target": 34963 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": v_count, "type": "VEC3", "min": min_p, "max": max_p },
            { "bufferView": 1, "componentType": 5126, "count": v_count, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5126, "count": v_count, "type": "VEC4" },
            { "bufferView": 3, "componentType": 5125, "count": i_count, "type": "SCALAR" }
        ]
    });

    let mut json_bytes = serde_json::to_vec(&gltf_json)?;
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    // JSON chunk
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    // BIN chunk
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);

    std::fs::write(path, glb)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const TWO_PARTS: &str = "\
o Base plate
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
f 1/1/1 2/2/1 3/3/1 4/4/1
o Fin
v 0 0 5
v\t1 0 5
v 0 1 5
f -3 -2 -1 # relative indices
";

    #[test]
    fn obj_objects_become_separate_solids() {
        let solids = parse_obj_objects(TWO_PARTS, "file").expect("valid OBJ");
        let summary: Vec<_> = solids
            .iter()
            .map(|s| {
                (
                    s.name.as_str(),
                    s.mesh.positions.len(),
                    s.mesh.indices.len(),
                )
            })
            .collect();
        assert_eq!(summary, [("Base plate", 4, 2), ("Fin", 3, 1)]);
        assert_eq!(solids[1].mesh.bounds().0[2], 5.0);
        let merged = parse_obj(TWO_PARTS).expect("valid OBJ");
        assert_eq!((merged.positions.len(), merged.indices.len()), (7, 3));
    }

    #[test]
    fn damaged_obj_files_are_rejected_with_the_line() {
        let missing = parse_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n").unwrap_err();
        assert!(missing.to_string().contains("line 4"), "{missing}");
        let garbled = parse_obj("v 0 0 0\nv 1 x 0\n").unwrap_err();
        assert!(garbled.to_string().contains("line 2"), "{garbled}");
        assert!(parse_obj("# empty\n").is_err());
    }

    fn binary_stl(mesh: &TriMesh) -> Vec<u8> {
        let mut out = vec![0_u8; 80];
        out.extend((mesh.indices.len() as u32).to_le_bytes());
        for t in &mesh.indices {
            out.extend([0_u8; 12]);
            for &v in t {
                for c in mesh.positions[v as usize] {
                    out.extend(c.to_le_bytes());
                }
            }
            out.extend([0_u8; 2]);
        }
        out
    }

    #[test]
    fn stl_files_from_real_exporters_are_read() {
        let cube = TriMesh::box_solid([0.0; 3], [1.0, 2.0, 3.0]);
        let mut bytes = binary_stl(&cube);
        bytes.extend(b"trailing colour block");
        let mesh = parse_stl(&bytes).expect("binary STL with trailing data");
        assert_eq!(mesh.indices.len(), 12);
        assert_eq!(mesh.bounds(), cube.bounds());
        // Zero normals in the file are replaced by the ones that follow from the winding.
        assert_eq!(mesh.normals[0], [0.0, 0.0, 1.0]);

        let ascii = "solid a\nfacet normal 0 0 1\nouter loop\n\
            vertex\t0 0 0\nVERTEX 1 0 0\nendloop\nendfacet\n\
            facet normal 0 0 1\nouter loop\n\
            vertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid a\n";
        let mesh = parse_stl(ascii.as_bytes()).expect("ASCII STL");
        assert_eq!(
            mesh.indices.len(),
            1,
            "the facet with two vertices is dropped"
        );
        assert_eq!(mesh.bounds().1, [1.0, 1.0, 0.0]);

        // A truncated binary file must not be read past its end.
        assert!(parse_stl(&bytes[..200]).is_err());
    }

    #[test]
    fn mean_load_matches_the_integral_of_the_instantaneous_load() {
        let profiles = [
            HeatLoadProfile::StepPulse {
                t_on_s: 1.3,
                t_off_s: 4.1,
                off_fraction: 0.2,
            },
            HeatLoadProfile::PeriodicPwm {
                period_s: 0.9,
                duty_cycle: 0.35,
                low_fraction: 0.1,
            },
        ];
        for p in profiles {
            for (t0, t1) in [(0.0, 7.0), (1.0, 1.5), (3.9, 4.4), (0.2, 0.3)] {
                let n = 20_000;
                let sum: f64 = (0..n)
                    .map(|i| p.scale_at(t0 + (t1 - t0) * (i as f64 + 0.5) / n as f64))
                    .sum();
                let numeric = sum / n as f64;
                let exact = p.mean_scale(t0, t1);
                assert!(
                    (exact - numeric).abs() < 1e-3,
                    "{p:?} {t0}..{t1}: {exact} {numeric}"
                );
            }
        }
    }

    #[test]
    fn fin_tip_probe_lies_inside_a_fin_for_any_fin_count() {
        for fin_count in 2..24 {
            let scene = ThermalScene3D::from_heatsink(&HeatsinkParams {
                fin_count,
                ..Default::default()
            });
            let p = scene.probes[2].pos_m;
            let inside = scene.bodies.iter().any(|b| {
                let (lo, hi) = b.mesh.bounds();
                (0..3).all(|a| lo[a] <= p[a] && p[a] <= hi[a])
            });
            assert!(inside, "{fin_count} fins");
        }
    }
}
