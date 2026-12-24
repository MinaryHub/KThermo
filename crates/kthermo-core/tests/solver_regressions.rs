//! Regression tests for the 3D solver, one per defect found in the original implementation.
//! Closed-form accuracy cases live in `kthermo_core::benchmarks`.

use kthermo_core::materials::{SolidMaterial, SolidMaterialId};
use kthermo_core::mesh3d::{
    BodyPart, FaceBoundaryKind, FaceBoundaryPatch, FaceSide, HeatLoadProfile, ThermalPreset3D,
    ThermalScene3D, TriMesh, VolumeShape,
};
use kthermo_core::solver3d::{
    run_mesh_convergence_study, sample_solution_at_point, solve_thermal_3d, ThermalSolution3D,
};

fn material(k: f64) -> SolidMaterial {
    let mut m = SolidMaterial::preset(SolidMaterialId::Custom);
    m.k_300_w_m_k = k;
    m.dk_dt = 0.0;
    m.rho_kg_m3 = 2700.0;
    m.cp_j_kg_k = 900.0;
    m.emissivity = 0.0;
    m
}

fn block(name: &str, min: [f32; 3], max: [f32; 3], k: f64, heat_power_w: f64) -> BodyPart {
    BodyPart {
        name: name.into(),
        material: SolidMaterialId::Custom,
        mesh: TriMesh::box_solid(min, max),
        shape: VolumeShape::Box { min, max },
        heat_power_w,
        fixed_temperature_k: None,
        custom_material: Some(material(k)),
        load_profile: HeatLoadProfile::Constant,
    }
}

/// Every side adiabatic except the listed ones.
fn scene(
    bodies: Vec<BodyPart>,
    grid: usize,
    open: &[(FaceSide, FaceBoundaryKind)],
) -> ThermalScene3D {
    let sealed = FaceSide::ALL.map(|s| (s, FaceBoundaryKind::Adiabatic));
    let face_bcs = sealed
        .iter()
        .chain(open)
        .map(|(side, kind)| FaceBoundaryPatch {
            body_name: None,
            side: *side,
            kind: *kind,
        })
        .collect();
    ThermalScene3D {
        bodies,
        t_ambient_k: 300.0,
        initial_temperature_k: 300.0,
        enable_radiation: false,
        insulate_bottom: false,
        grid_resolution: grid,
        probes: Vec::new(),
        face_bcs,
        ..ThermalScene3D::default()
    }
}

fn convection(h_w_m2_k: f64) -> FaceBoundaryKind {
    FaceBoundaryKind::Convection {
        h_w_m2_k,
        t_amb_k: 300.0,
    }
}

fn solve(scene: &ThermalScene3D) -> ThermalSolution3D {
    solve_thermal_3d(scene).expect("solve")
}

fn assert_close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: {actual} instead of {expected} (tolerance {tolerance})"
    );
}

/// A cube of 20 mm that heats up by `rate` kelvin per second and is otherwise insulated.
fn insulated_cube(rate: f64) -> ThermalScene3D {
    let mass = 2700.0 * 0.02_f64.powi(3);
    let part = block("Cube", [0.0; 3], [0.02; 3], 400.0, rate * mass * 900.0);
    scene(vec![part], 14, &[])
}

#[test]
fn heat_of_layers_thinner_than_the_grid_is_not_lost() {
    let bodies: Vec<BodyPart> = (0..12)
        .map(|i| {
            let z = i as f32 * 1.5e-4;
            block(
                &format!("L{i}"),
                [0.0, 0.0, z],
                [0.05, 0.05, z + 1.5e-4],
                50.0,
                1.0,
            )
        })
        .collect();
    let sol = solve(&scene(bodies, 24, &[(FaceSide::PosZ, convection(100.0))]));
    assert_close(sol.total_heat_in_w, 12.0, 1e-9, "heat input");
    assert_close(sol.q_convection_out_w, 12.0, 1e-4, "heat output");
    // Convective rise plus the mean of the parabola inside a slab that generates heat: q'' L / (3 k).
    let flux = 12.0 / 0.0025;
    let expected = 300.0 + flux / 100.0 + flux * 12.0 * 1.5e-4 / (3.0 * 50.0);
    assert_close(sol.t_mean_k, expected, 1e-3, "mean temperature");
}

#[test]
fn a_transient_covers_the_whole_requested_duration() {
    for (duration, dt) in [(600.0, 1.0), (3.0, 60.0), (10.0, 3.0)] {
        let mut sc = insulated_cube(0.05);
        sc.transient_duration_s = duration;
        sc.transient_dt_s = dt;
        let sol = solve(&sc);
        let end = sol.transient_frames.last().expect("frames");
        assert_close(end.time_s, duration, 1e-6 * duration, "end time");
        assert_close(
            sol.t_mean_k,
            300.0 + 0.05 * duration,
            1e-3 * duration,
            "end temperature",
        );
        assert!(
            sol.energy_balance_rel_err < 1e-5,
            "{}",
            sol.energy_balance_rel_err
        );
    }
}

#[test]
fn pulses_shorter_than_the_time_step_deliver_their_average_power() {
    let mut sc = insulated_cube(1.0);
    sc.transient_duration_s = 60.0;
    sc.transient_dt_s = 5.0;
    sc.bodies[0].load_profile = HeatLoadProfile::PeriodicPwm {
        period_s: 0.7,
        duty_cycle: 0.3,
        low_fraction: 0.1,
    };
    let sol = solve(&sc);
    // 0.3 + 0.7 * 0.1 on average, up to one incomplete period at the end.
    assert_close(sol.t_mean_k, 300.0 + 60.0 * 0.37, 0.7, "PWM temperature");
}

#[test]
fn heat_without_a_way_out_is_reported_instead_of_solved() {
    let err = solve_thermal_3d(&insulated_cube(1.0)).expect_err("no steady state exists");
    assert!(err.to_string().contains("Cube"), "{err}");
}

#[test]
fn invalid_input_is_rejected_with_the_name_of_the_part() {
    let open = [(FaceSide::PosZ, convection(50.0))];
    let part = || block("Plate", [0.0; 3], [0.02; 3], 200.0, 1.0);

    let mut sc = scene(vec![part()], 14, &open);
    sc.bodies[0].heat_power_w = f64::NAN;
    assert!(solve_thermal_3d(&sc)
        .expect_err("NaN heat")
        .to_string()
        .contains("Plate"));

    let mut sc = scene(vec![part()], 14, &open);
    sc.t_ambient_k = f64::INFINITY;
    assert!(solve_thermal_3d(&sc).is_err());

    assert!(solve_thermal_3d(&scene(Vec::new(), 14, &open)).is_err());
}

#[test]
fn contact_resistance_adds_exactly_its_own_temperature_drop() {
    let bodies = vec![
        block("Lower", [0.0; 3], [0.04, 0.04, 0.01], 200.0, 0.0),
        block("Upper", [0.0, 0.0, 0.01], [0.04, 0.04, 0.02], 200.0, 0.0),
    ];
    let q = 20_000.0;
    let mut sc = scene(
        bodies,
        20,
        &[
            (FaceSide::NegZ, FaceBoundaryKind::HeatFlux { q_w_m2: q }),
            (FaceSide::PosZ, convection(1000.0)),
        ],
    );
    sc.default_contact_resistance_m2_k_w = 2e-4;
    let sol = solve(&sc);
    let bottom = sample_solution_at_point(&sol, [0.02, 0.02, 0.0]).expect("inside");
    assert_close(
        bottom,
        300.0 + q * (1e-3 + 0.02 / 200.0 + 2e-4),
        0.01,
        "heated face",
    );
}

/// Conduction must not depend on which axis the heat flows along.
#[test]
fn the_solution_does_not_depend_on_the_axis() {
    let run = |axis: usize, inlet: FaceSide, outlet: FaceSide| {
        let mut size = [0.02_f32; 3];
        size[axis] = 0.05;
        let sc = scene(
            vec![block("Bar", [0.0; 3], size, 15.0, 2.0)],
            24,
            &[
                (inlet, FaceBoundaryKind::HeatFlux { q_w_m2: 5000.0 }),
                (outlet, convection(300.0)),
            ],
        );
        let sol = solve(&sc);
        (sol.t_max_k, sol.t_min_k)
    };
    let x = run(0, FaceSide::NegX, FaceSide::PosX);
    let y = run(1, FaceSide::NegY, FaceSide::PosY);
    let z = run(2, FaceSide::NegZ, FaceSide::PosZ);
    for other in [y, z] {
        assert_close(other.0, x.0, 1e-3, "peak");
        assert_close(other.1, x.1, 1e-3, "minimum");
    }
}

/// An imported mesh has no analytic shape, but must give the same answer as the shape it describes.
#[test]
fn a_meshed_cylinder_behaves_like_the_analytic_one() {
    let shape = VolumeShape::CylinderZ {
        center_xy: [0.0, 0.0],
        z0: 0.0,
        z1: 0.05,
        r_inner: 0.0,
        r_outer: 0.015,
    };
    let solve_as = |shape: VolumeShape| {
        let mut rod = block("Rod", [0.0; 3], [0.01; 3], 200.0, 10.0);
        rod.mesh = TriMesh::cylinder_z([0.0, 0.0], 0.0, 0.05, 0.0, 0.015, 96);
        rod.shape = shape;
        let all = FaceSide::ALL.map(|s| (s, convection(40.0)));
        solve(&scene(vec![rod], 24, &all))
    };
    let area = 2.0 * std::f64::consts::PI * 0.015 * (0.05 + 0.015);
    let expected = 300.0 + 10.0 / (40.0 * area);
    let rise = expected - 300.0;
    for sol in [solve_as(shape), solve_as(VolumeShape::CustomMesh)] {
        assert_close(sol.t_mean_k, expected, 0.01 * rise, "mean temperature");
    }
}

#[test]
fn every_preset_conserves_energy_and_places_its_probes_in_solids() {
    for preset in ThermalPreset3D::ALL {
        let mut sc = ThermalScene3D::from_preset(preset);
        sc.grid_resolution = 24;
        let sol = solve(&sc);
        assert!(
            sol.energy_balance_rel_err < 1e-4,
            "{preset:?}: energy error {}",
            sol.energy_balance_rel_err
        );
        assert!(
            !sol.diagnosis_en.contains("without grid cells"),
            "{preset:?}: {}",
            sol.diagnosis_en
        );
        for p in &sc.probes {
            let t = sample_solution_at_point(&sol, p.pos_m);
            assert!(
                t.is_some(),
                "{preset:?}: probe {} is outside every body",
                p.name
            );
        }
    }
}

#[test]
fn a_saved_solution_can_still_be_sampled() {
    let sc = scene(
        vec![block("Bar", [0.0; 3], [0.02, 0.02, 0.05], 15.0, 5.0)],
        24,
        &[(FaceSide::PosZ, convection(300.0))],
    );
    let sol = solve(&sc);
    let json = serde_json::to_string(&sol).expect("serialize");
    let restored: ThermalSolution3D = serde_json::from_str(&json).expect("deserialize");
    let p = [0.01, 0.01, 0.02];
    let (a, b) = (
        sample_solution_at_point(&sol, p),
        sample_solution_at_point(&restored, p),
    );
    let rise = sol.t_max_k - sol.t_min_k;
    assert_close(
        b.expect("inside"),
        a.expect("inside"),
        0.03 * rise,
        "restored sample",
    );
}

#[test]
fn mesh_convergence_study_brackets_the_exact_answer() {
    // Uniform generation in a slab with a parabolic profile: a smooth, second-order problem.
    let part = block("Slab", [0.0; 3], [0.02, 0.02, 0.04], 10.0, 40.0);
    let sc = scene(vec![part], 24, &[(FaceSide::PosZ, convection(500.0))]);
    let study = run_mesh_convergence_study(&sc, &[16, 24, 36]).expect("study");
    assert_eq!(study.points.len(), 3);
    let area = 0.02 * 0.02;
    let q_vol = 40.0 / (area * 0.04);
    let exact_c: f64 = 300.0 + 40.0 / (500.0 * area) + q_vol * 0.04 * 0.04 / 20.0 - 273.15;
    let band = (study.gci_fine_pct / 100.0 * exact_c.abs()).max(0.01);
    assert_close(study.richardson_t_max_c, exact_c, band, "extrapolated peak");
}

/// Fins of 0.4 mm on a 3.6 mm display grid: the flow model must see their true blockage.
#[test]
fn channel_flow_sees_fins_thinner_than_a_display_cell() {
    let run = |grid: usize| {
        let mut bodies = vec![block("Base", [0.0; 3], [0.08, 0.08, 0.004], 200.0, 40.0)];
        for i in 0..20 {
            let x = i as f32 * (0.08 - 4e-4) / 19.0;
            let (min, max) = ([x, 0.0, 0.004], [x + 4e-4, 0.08, 0.034]);
            bodies.push(block(&format!("Fin{i}"), min, max, 200.0, 0.0));
        }
        let mut sc = scene(bodies, grid, &[]);
        sc.face_bcs.clear();
        sc.cfd.enabled = true;
        sc.cfd.inlet_velocity_m_s = 3.0;
        sc.cfd.t_inlet_k = 300.0;
        solve(&sc)
    };
    let (coarse, fine) = (run(22), run(60));
    let dp = |s: &ThermalSolution3D| s.cfd_result.as_ref().expect("flow").pressure_drop_pa;
    assert_close(dp(&coarse), dp(&fine), 0.01 * dp(&fine), "pressure drop");
    let rise = fine.t_max_k - 300.0;
    assert_close(
        coarse.t_max_k,
        fine.t_max_k,
        0.02 * rise,
        "peak temperature",
    );
}
