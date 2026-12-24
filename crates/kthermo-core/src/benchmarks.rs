//! Verification suite for the 3D solver: closed-form heat-transfer solutions and NAFEMS T4.

use std::fmt::Write as _;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::materials::{erf, SolidMaterial, SolidMaterialId};
use crate::mesh3d::{
    BodyPart, FaceBoundaryKind, FaceBoundaryPatch, FaceSide, HeatLoadProfile, ThermalScene3D,
    TriMesh, VolumeShape,
};
use crate::solver3d::{
    sample_solution_at_point, solve_thermal_3d, ThermalSolution3D, STEFAN_BOLTZMANN,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchmarkCaseResult {
    pub id: String,
    pub name_ko: String,
    pub name_en: String,
    /// Closed-form (or published) reference value.
    pub analytical_value: f64,
    pub numerical_value: f64,
    pub unit: String,
    pub abs_error: f64,
    /// Error relative to the temperature difference that drives the case [%].
    pub rel_error_pct: f64,
    pub tolerance_pct: f64,
    pub passed: bool,
    pub solve_time_ms: f64,
    pub reference_formula: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchmarkSuiteResult {
    pub kthermo_version: String,
    pub all_passed: bool,
    pub passed_count: usize,
    pub total_count: usize,
    pub max_rel_error_pct: f64,
    pub cases: Vec<BenchmarkCaseResult>,
    pub summary_ko: String,
    pub summary_en: String,
}

/// Box scene for a verification case: adiabatic unless `face_bcs` says otherwise.
fn slab_scene(title: &str, bodies: Vec<BodyPart>, grid: usize) -> ThermalScene3D {
    ThermalScene3D {
        title: title.into(),
        bodies,
        enable_radiation: false,
        insulate_bottom: false,
        grid_resolution: grid,
        probes: Vec::new(),
        contact_interfaces: Vec::new(),
        default_contact_resistance_m2_k_w: 0.0,
        face_bcs: FaceSide::ALL
            .iter()
            .map(|&side| face(side, FaceBoundaryKind::Adiabatic))
            .collect(),
        ..ThermalScene3D::default()
    }
}

/// Later patches on the same side override earlier ones.
fn face(side: FaceSide, kind: FaceBoundaryKind) -> FaceBoundaryPatch {
    FaceBoundaryPatch {
        body_name: None,
        side,
        kind,
    }
}

fn convection(h_w_m2_k: f64, t_c: f64) -> FaceBoundaryKind {
    FaceBoundaryKind::Convection {
        h_w_m2_k,
        t_amb_k: t_c + 273.15,
    }
}

fn fixed(t_c: f64) -> FaceBoundaryKind {
    FaceBoundaryKind::FixedTemp { t_k: t_c + 273.15 }
}

fn material(k: f64, rho: f64, cp: f64) -> SolidMaterial {
    let mut m = SolidMaterial::preset(SolidMaterialId::Custom);
    m.k_300_w_m_k = k;
    m.dk_dt = 0.0;
    m.rho_kg_m3 = rho;
    m.cp_j_kg_k = cp;
    m.emissivity = 0.0;
    m
}

fn body(name: &str, shape: VolumeShape, mat: SolidMaterial, heat_power_w: f64) -> BodyPart {
    let mesh = match shape {
        VolumeShape::Box { min, max } => TriMesh::box_solid(min, max),
        VolumeShape::CylinderZ {
            center_xy,
            z0,
            z1,
            r_inner,
            r_outer,
        } => TriMesh::cylinder_z(center_xy, z0, z1, r_inner, r_outer, 72),
        VolumeShape::CustomMesh => TriMesh::new(),
    };
    BodyPart {
        name: name.into(),
        material: SolidMaterialId::Custom,
        mesh,
        shape,
        heat_power_w,
        fixed_temperature_k: None,
        custom_material: Some(mat),
        load_profile: HeatLoadProfile::Constant,
    }
}

fn block(name: &str, max: [f32; 3], mat: SolidMaterial, heat_power_w: f64) -> BodyPart {
    let min = [0.0; 3];
    body(name, VolumeShape::Box { min, max }, mat, heat_power_w)
}

/// Exact answer of a case and how the numerical one compares.
struct CaseSpec {
    id: &'static str,
    name_ko: &'static str,
    name_en: &'static str,
    formula: &'static str,
    exact_c: f64,
    /// Temperature difference that drives the problem. Errors are relative to it: dividing by a
    /// Celsius reading would make the percentage depend on the temperature level.
    scale_k: f64,
    tolerance_pct: f64,
}

fn run_case(
    cases: &mut Vec<BenchmarkCaseResult>,
    spec: CaseSpec,
    scene: &ThermalScene3D,
    read_k: impl Fn(&ThermalSolution3D) -> Option<f64>,
) -> anyhow::Result<()> {
    let t0 = std::time::Instant::now();
    let sol = solve_thermal_3d(scene)?;
    let numerical_value = read_k(&sol)
        .ok_or_else(|| anyhow::anyhow!("{}: probe point lies outside the solid", spec.id))?
        - 273.15;
    let abs_error = (numerical_value - spec.exact_c).abs();
    let rel_error_pct = abs_error / spec.scale_k * 100.0;
    cases.push(BenchmarkCaseResult {
        id: spec.id.into(),
        name_ko: spec.name_ko.into(),
        name_en: spec.name_en.into(),
        analytical_value: spec.exact_c,
        numerical_value,
        unit: "°C".into(),
        abs_error,
        rel_error_pct,
        tolerance_pct: spec.tolerance_pct,
        passed: rel_error_pct <= spec.tolerance_pct,
        solve_time_ms: t0.elapsed().as_secs_f64() * 1e3,
        reference_formula: spec.formula.into(),
    });
    Ok(())
}

/// Runs the verification suite: closed-form solutions and the NAFEMS T4 benchmark against the 3D
/// solver. Errors are relative to the temperature difference that drives each case.
pub fn run_vv_benchmarks() -> anyhow::Result<BenchmarkSuiteResult> {
    use std::f64::consts::PI;
    let mut cases = Vec::with_capacity(11);
    let at = |p: [f32; 3]| move |sol: &ThermalSolution3D| sample_solution_at_point(sol, p);

    // 1. Plane wall: heat flux in, convection out.
    {
        let (l, q, h, k, t_inf) = (0.04, 20_000.0, 100.0, 50.0, 25.0);
        let part = block(
            "Slab",
            [0.04, 0.04, l as f32],
            material(k, 2700.0, 900.0),
            0.0,
        );
        let mut scene = slab_scene("VV1_PlaneWall", vec![part], 28);
        scene.face_bcs.extend([
            face(FaceSide::NegZ, FaceBoundaryKind::HeatFlux { q_w_m2: q }),
            face(FaceSide::PosZ, convection(h, t_inf)),
        ]);
        let spec = CaseSpec {
            id: "VV-01",
            name_ko: "1D 평판 전도 + 대류 경계 (가열면 표면온도)",
            name_en: "1D plane wall, flux in / convection out (heated surface)",
            formula: "T(0) = T_inf + q''/h + q'' L/k",
            exact_c: t_inf + q / h + q * l / k,
            scale_k: q / h + q * l / k,
            tolerance_pct: 0.1,
        };
        run_case(&mut cases, spec, &scene, at([0.02, 0.02, 0.0]))?;
    }

    // 2. Uniform heat generation between two cold faces.
    {
        let (half, q_total, k, ts) = (0.02, 40.0, 10.0, 30.0);
        let part = block("GenSlab", [0.04; 3], material(k, 2700.0, 900.0), q_total);
        let mut scene = slab_scene("VV2_HeatGeneration", vec![part], 28);
        scene
            .face_bcs
            .extend([FaceSide::NegZ, FaceSide::PosZ].map(|s| face(s, fixed(ts))));
        let rise = q_total / 0.04_f64.powi(3) * half * half / (2.0 * k);
        let spec = CaseSpec {
            id: "VV-02",
            name_ko: "균일 체적발열 포물선 온도 분포 (Poisson 해석해)",
            name_en: "Uniform volumetric heat generation (parabolic profile)",
            formula: "T_center = T_s + q_dot L^2 / (2k)",
            exact_c: ts + rise,
            scale_k: rise,
            tolerance_pct: 1.0,
        };
        run_case(&mut cases, spec, &scene, at([0.02, 0.02, 0.02]))?;
    }

    // 3. Hollow cylinder, hot core, convection outside.
    {
        let (r1, r2, len) = (0.02_f64, 0.05_f64, 0.04_f32);
        let (t1, t_inf, h, k) = (100.0, 20.0, 200.0, 25.0);
        let ring = |r_inner: f64, r_outer: f64| VolumeShape::CylinderZ {
            center_xy: [0.0, 0.0],
            z0: 0.0,
            z1: len,
            r_inner: r_inner as f32,
            r_outer: r_outer as f32,
        };
        let mut core = body("Core", ring(0.0, r1), material(400.0, 8900.0, 385.0), 0.0);
        core.fixed_temperature_k = Some(t1 + 273.15);
        let wall = body("Wall", ring(r1, r2), material(k, 2700.0, 900.0), 0.0);
        let mut scene = slab_scene("VV3_HollowCylinder", vec![core, wall], 48);
        scene.face_bcs.extend(
            [
                FaceSide::NegX,
                FaceSide::PosX,
                FaceSide::NegY,
                FaceSide::PosY,
            ]
            .map(|s| face(s, convection(h, t_inf))),
        );
        let q_len = 2.0 * PI * (t1 - t_inf) / ((r2 / r1).ln() / k + 1.0 / (h * r2));
        let r = 0.035;
        let spec = CaseSpec {
            id: "VV-03",
            name_ko: "중공 원통 반경방향 전도 (로그 온도 분포)",
            name_en: "Hollow cylinder radial conduction (logarithmic profile)",
            formula: "T(r) = T1 - q'/(2 pi k) ln(r/r1)",
            exact_c: t1 - q_len / (2.0 * PI * k) * (r / r1).ln(),
            scale_k: t1 - t_inf,
            tolerance_pct: 1.5, // circular wall on a Cartesian grid
        };
        // Average over directions: the staircase error alternates around the circumference.
        run_case(&mut cases, spec, &scene, |sol| {
            let n = 24;
            let sum: Option<f64> = (0..n)
                .map(|i| {
                    let a = 2.0 * PI * i as f64 / n as f64;
                    let p = [(r * a.cos()) as f32, (r * a.sin()) as f32, 0.5 * len];
                    sample_solution_at_point(sol, p)
                })
                .sum();
            sum.map(|s| s / n as f64)
        })?;
    }

    // 4. Lumped cooling of a copper cube.
    {
        let (a, h, t0, t_inf, duration) = (0.02, 25.0, 120.0, 20.0, 120.0);
        let mut cu = SolidMaterial::preset(SolidMaterialId::CopperC10200);
        cu.emissivity = 0.0;
        let tau = cu.rho_kg_m3 * a * cu.cp_j_kg_k / (6.0 * h);
        let part = block("CopperCube", [a as f32; 3], cu, 0.0);
        let mut scene = slab_scene("VV4_LumpedCooling", vec![part], 16);
        scene.face_bcs = FaceSide::ALL.map(|s| face(s, convection(h, t_inf))).into();
        scene.initial_temperature_k = t0 + 273.15;
        scene.transient_duration_s = duration;
        scene.transient_dt_s = 4.0;
        let spec = CaseSpec {
            id: "VV-04",
            name_ko: "과도 집중용량 냉각 (지수 해석해)",
            name_en: "Transient lumped-capacitance cooling (exponential)",
            formula: "T(t) = T_inf + (T0 - T_inf) exp(-h A t / (rho V cp))",
            exact_c: t_inf + (t0 - t_inf) * (-duration / tau).exp(),
            scale_k: t0 - t_inf,
            tolerance_pct: 0.1,
        };
        run_case(&mut cases, spec, &scene, |sol| Some(sol.t_mean_k))?;
    }

    // 5. NAFEMS T4: 2D conduction with convection, 0.6 m x 1.0 m plate.
    {
        let part = block("Plate", [0.6, 1.0, 0.1], material(52.0, 7850.0, 460.0), 0.0);
        let mut scene = slab_scene("VV5_NAFEMS_T4", vec![part], 80);
        scene.face_bcs.extend([
            face(FaceSide::NegY, fixed(100.0)),
            face(FaceSide::PosX, convection(750.0, 0.0)),
            face(FaceSide::PosY, convection(750.0, 0.0)),
        ]);
        let spec = CaseSpec {
            id: "VV-05",
            name_ko: "NAFEMS T4 — 대류가 있는 2차원 열전도 (점 E)",
            name_en: "NAFEMS T4 - two-dimensional heat transfer with convection (point E)",
            formula: "NAFEMS target T_E(0.6, 0.2) = 18.3 C",
            exact_c: 18.3,
            scale_k: 100.0,
            tolerance_pct: 0.5,
        };
        run_case(&mut cases, spec, &scene, at([0.6, 0.2, 0.05]))?;
    }

    // 6. Layered stack with a 0.2 mm interface film, far thinner than the grid spacing.
    {
        let (q, h, t_inf) = (1e5, 5000.0, 25.0);
        let layers = [(5e-3, 200.0), (2e-4, 1.0), (5e-3, 200.0)];
        let mut z = 0.0_f32;
        let bodies = layers
            .iter()
            .enumerate()
            .map(|(i, &(t, k))| {
                let (min, max) = ([0.0, 0.0, z], [0.05, 0.05, z + t as f32]);
                z = max[2];
                let shape = VolumeShape::Box { min, max };
                body(
                    &format!("Layer_{i}"),
                    shape,
                    material(k, 2700.0, 900.0),
                    0.0,
                )
            })
            .collect();
        let mut scene = slab_scene("VV6_ThinFilmStack", bodies, 24);
        scene.face_bcs.extend([
            face(FaceSide::NegZ, FaceBoundaryKind::HeatFlux { q_w_m2: q }),
            face(FaceSide::PosZ, convection(h, t_inf)),
        ]);
        let rise = q * (1.0 / h + layers.iter().map(|(t, k)| t / k).sum::<f64>());
        let spec = CaseSpec {
            id: "VV-06",
            name_ko: "0.2 mm 박막(TIM) 적층 열저항 직렬 합",
            name_en: "Layered wall with a 0.2 mm film (series resistances)",
            formula: "T(0) = T_inf + q'' (1/h + sum t_i/k_i)",
            exact_c: t_inf + rise,
            scale_k: rise,
            tolerance_pct: 0.1,
        };
        run_case(&mut cases, spec, &scene, at([0.025, 0.025, 0.0]))?;
    }

    // 7. Convection from a conductive cylinder: checks the wetted area of a curved surface.
    {
        let (r, len, q, h, t_inf) = (0.02, 0.06, 20.0, 50.0, 25.0);
        let shape = VolumeShape::CylinderZ {
            center_xy: [0.0, 0.0],
            z0: 0.0,
            z1: len as f32,
            r_inner: 0.0,
            r_outer: r as f32,
        };
        let part = body("Rod", shape, material(5000.0, 2700.0, 900.0), q);
        let mut scene = slab_scene("VV7_CylinderConvection", vec![part], 24);
        scene.face_bcs = FaceSide::ALL.map(|s| face(s, convection(h, t_inf))).into();
        let rise = q / (h * (2.0 * PI * r * len + 2.0 * PI * r * r));
        let spec = CaseSpec {
            id: "VV-07",
            name_ko: "원통 표면 대류 방열 (곡면 유효면적)",
            name_en: "Convection from a cylinder (curved wetted area)",
            formula: "T = T_inf + Q / (h A)",
            exact_c: t_inf + rise,
            scale_k: rise,
            tolerance_pct: 0.5,
        };
        run_case(&mut cases, spec, &scene, |sol| Some(sol.t_mean_k))?;
    }

    // 8. Thin plate fin: tip temperature from fin theory.
    {
        let (l, t, h, k, tb, t_inf) = (0.04, 1e-3, 50.0, 50.0, 100.0, 25.0);
        let part = block(
            "Fin",
            [t as f32, 0.02, l as f32],
            material(k, 2700.0, 900.0),
            0.0,
        );
        let mut scene = slab_scene("VV8_PlateFin", vec![part], 40);
        scene.face_bcs.extend([
            face(FaceSide::NegZ, fixed(tb)),
            face(FaceSide::NegX, convection(h, t_inf)),
            face(FaceSide::PosX, convection(h, t_inf)),
        ]);
        let ml = (2.0 * h / (k * t)).sqrt() * l;
        let spec = CaseSpec {
            id: "VV-08",
            name_ko: "평판 핀 끝단 온도 (핀 이론)",
            name_en: "Plate-fin tip temperature (fin theory)",
            formula: "theta_tip / theta_b = 1 / cosh(m L), m = sqrt(2h / (k t))",
            exact_c: t_inf + (tb - t_inf) / ml.cosh(),
            scale_k: tb - t_inf,
            tolerance_pct: 0.3,
        };
        run_case(&mut cases, spec, &scene, at([0.5e-3, 0.01, l as f32]))?;
    }

    // 9. Radiation-dominated equilibrium: a poor conductor, so surface and interior differ.
    {
        let (q, l, k, eps, h, t_inf) = (3000.0, 0.02, 0.5, 0.8, 0.05, 27.0);
        let mut mat = material(k, 2000.0, 1000.0);
        mat.emissivity = eps;
        let part = block("Radiator", [0.02, 0.02, l as f32], mat, 0.0);
        let mut scene = slab_scene("VV9_SurfaceRadiation", vec![part], 20);
        scene.enable_radiation = true;
        scene.t_ambient_k = t_inf + 273.15;
        scene.face_bcs.extend([
            face(FaceSide::NegZ, FaceBoundaryKind::HeatFlux { q_w_m2: q }),
            face(FaceSide::PosZ, convection(h, t_inf)),
        ]);
        // Bisection on h (Ts - T_inf) + eps sigma (Ts^4 - T_inf^4) = q.
        let t_inf_k: f64 = t_inf + 273.15;
        let (mut lo, mut hi) = (t_inf_k, 3000.0_f64);
        for _ in 0..100 {
            let ts = 0.5 * (lo + hi);
            let out = h * (ts - t_inf_k) + eps * STEFAN_BOLTZMANN * (ts.powi(4) - t_inf_k.powi(4));
            if out < q {
                lo = ts;
            } else {
                hi = ts;
            }
        }
        let spec = CaseSpec {
            id: "VV-09",
            name_ko: "비선형 표면 복사 평형 (저전도체 가열면 온도)",
            name_en: "Nonlinear surface radiation balance (heated face, poor conductor)",
            formula: "q'' = h (Ts - T_inf) + eps sigma (Ts^4 - T_inf^4), T(0) = Ts + q'' L/k",
            exact_c: lo - 273.15 + q * l / k,
            scale_k: lo - t_inf_k + q * l / k,
            tolerance_pct: 0.1,
        };
        run_case(&mut cases, spec, &scene, at([0.01, 0.01, 0.0]))?;
    }

    // 10. Semi-infinite solid with a sudden surface temperature: space and time accuracy together.
    {
        let (k, rho, cp, t0, ts, x, time) = (40.0, 7800.0, 500.0, 20.0, 120.0, 0.02, 20.0_f64);
        let part = block("HalfSpace", [0.02, 0.02, 0.16], material(k, rho, cp), 0.0);
        let mut scene = slab_scene("VV10_HalfSpace", vec![part], 96);
        scene.face_bcs.push(face(FaceSide::NegZ, fixed(ts)));
        scene.initial_temperature_k = t0 + 273.15;
        scene.transient_duration_s = time;
        scene.transient_dt_s = 0.5;
        let eta = x / (2.0 * (k / (rho * cp) * time).sqrt());
        let spec = CaseSpec {
            id: "VV-10",
            name_ko: "반무한 고체 표면온도 급변 과도 전도 (erfc 해)",
            name_en: "Semi-infinite solid, step in surface temperature (erfc)",
            formula: "T(x,t) = T0 + (Ts - T0) erfc(x / (2 sqrt(alpha t)))",
            exact_c: t0 + (ts - t0) * (1.0 - erf(eta)),
            scale_k: ts - t0,
            tolerance_pct: 0.3,
        };
        run_case(&mut cases, spec, &scene, at([0.01, 0.01, x as f32]))?;
    }

    // 11. Heating a phase-change block through its melting range with coarse time steps.
    {
        let (q, duration, t0, a) = (20.0, 240.0, 26.85, 0.02);
        let mut pcm = material(400.0, 2000.0, 1000.0);
        pcm.latent_heat_j_kg = 200e3;
        pcm.melt_temp_k = 328.0;
        pcm.melt_band_k = 1.0;
        let mass = pcm.rho_kg_m3 * f64::powi(a, 3);
        let rise = (q * duration / mass - pcm.latent_heat_j_kg) / pcm.cp_j_kg_k;
        let part = block("PcmBlock", [a as f32; 3], pcm, q);
        let mut scene = slab_scene("VV11_LatentHeat", vec![part], 14);
        scene.initial_temperature_k = t0 + 273.15;
        scene.transient_duration_s = duration;
        scene.transient_dt_s = 10.0;
        let spec = CaseSpec {
            id: "VV-11",
            name_ko: "상변화(PCM) 잠열 에너지 보존",
            name_en: "Phase change: latent-heat energy conservation",
            formula: "T_end = T0 + (Q t / m - L) / cp",
            exact_c: t0 + rise,
            scale_k: rise,
            tolerance_pct: 0.1,
        };
        run_case(&mut cases, spec, &scene, |sol| Some(sol.t_mean_k))?;
    }

    let passed_count = cases.iter().filter(|c| c.passed).count();
    let total_count = cases.len();
    let all_passed = passed_count == total_count;
    let max_rel_error_pct = cases
        .iter()
        .map(|c| c.rel_error_pct)
        .fold(0.0_f64, f64::max);

    let summary_ko = format!(
        "NAFEMS / 해석해 V&V 검증 완료 ({passed_count}/{total_count} PASS | 최대 상대오차 {max_rel_error_pct:.2}%)"
    );
    let summary_en = format!(
        "NAFEMS / Analytical V&V Benchmarks ({passed_count}/{total_count} PASS | Max Rel Error {max_rel_error_pct:.2}%)"
    );

    Ok(BenchmarkSuiteResult {
        kthermo_version: env!("CARGO_PKG_VERSION").into(),
        all_passed,
        passed_count,
        total_count,
        max_rel_error_pct,
        cases,
        summary_ko,
        summary_en,
    })
}

/// Generates a standalone HTML V&V Verification Certificate suitable for QA / engineering audits.
pub fn generate_vv_certificate_html(res: &BenchmarkSuiteResult) -> String {
    let mut rows = String::new();
    for c in &res.cases {
        let badge = if c.passed {
            "<span style=\"color:#4ade80;font-weight:700\">PASS</span>"
        } else {
            "<span style=\"color:#f87171;font-weight:700\">FAIL</span>"
        };
        let _ = writeln!(
            rows,
            "<tr><td><b>{}</b></td><td>{}<br/><small style=\"color:#94a3b8\">{}</small></td><td>{:.3} {}</td><td>{:.3} {}</td><td>{:.3}% (≤ {:.1}%)</td><td>{:.0} ms</td><td>{}</td></tr>",
            c.id,
            c.name_ko,
            c.reference_formula,
            c.analytical_value,
            c.unit,
            c.numerical_value,
            c.unit,
            c.rel_error_pct,
            c.tolerance_pct,
            c.solve_time_ms,
            badge
        );
    }
    format!(
        r#"<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"/>
<title>KThermo v{ver} NAFEMS / Analytical V&amp;V Certificate</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#0b101b; color:#e2e8f0; margin:28px; }}
h1 {{ color:#38bdf8; }}
table {{ width:100%; border-collapse:collapse; margin-top:16px; font-size:13px; }}
th, td {{ border:1px solid #24324a; padding:9px 11px; text-align:left; }}
th {{ background:#162033; color:#93c5fd; }}
</style></head><body>
<h1>KThermo v{ver} — Solver Verification &amp; Validation Certificate</h1>
<p>{summary}</p>
<table>
<thead><tr><th>ID</th><th>Benchmark Case &amp; Analytical Formula</th><th>Analytical</th><th>KThermo FVM</th><th>Rel Error</th><th>Time</th><th>Status</th></tr></thead>
<tbody>{rows}</tbody>
</table>
</body></html>"#,
        ver = res.kthermo_version,
        summary = res.summary_ko,
        rows = rows
    )
}

pub fn export_vv_certificate_html(path: &Path, res: &BenchmarkSuiteResult) -> anyhow::Result<()> {
    std::fs::write(path, generate_vv_certificate_html(res))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_verification_case_passes() {
        let res = run_vv_benchmarks().expect("V&V suite");
        for c in &res.cases {
            println!(
                "{} exact {:.3} numerical {:.3} error {:.3}% (<= {}%) {:.0} ms",
                c.id,
                c.analytical_value,
                c.numerical_value,
                c.rel_error_pct,
                c.tolerance_pct,
                c.solve_time_ms
            );
        }
        assert!(res.all_passed, "failed: {:#?}", res.cases);
        assert_eq!(res.passed_count, res.total_count);
        assert_eq!(res.total_count, 11);
        let html = generate_vv_certificate_html(&res);
        assert!(res.cases.iter().all(|c| html.contains(&c.id)));
    }
}
