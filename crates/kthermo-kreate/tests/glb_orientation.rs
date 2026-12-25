//! KThermo writes thermal overlays as glTF, and Kreate converts glTF's Y-up axes to its own Z-up.
//! An overlay therefore only lines up with the part it belongs to if the export converts as well.

use std::collections::BTreeMap;

use kthermo_core::materials::SolidMaterialId;
use kthermo_core::mesh3d::{export_thermal_glb, TriMesh};
use kthermo_kreate::native_io::load_kreate_or_cad_file;

#[test]
fn exported_overlay_keeps_its_position_in_kreate() {
    let (min, max) = ([0.01, 0.02, 0.03], [0.05, 0.08, 0.10]);
    let mesh = TriMesh::box_solid(min, max);
    let colors = vec![[1.0, 0.5, 0.0]; mesh.positions.len()];
    let path = std::env::temp_dir().join(format!("kthermo_axes_{}.glb", std::process::id()));
    export_thermal_glb(&path, &mesh, &colors).expect("export");
    let bodies = load_kreate_or_cad_file(&path, SolidMaterialId::Aluminum6061, &BTreeMap::new())
        .expect("import");
    std::fs::remove_file(&path).ok();

    assert_eq!(bodies.len(), 1);
    let (lo, hi) = bodies[0].mesh.bounds();
    for a in 0..3 {
        assert!((lo[a] - min[a]).abs() < 1e-6, "min {lo:?} != {min:?}");
        assert!((hi[a] - max[a]).abs() < 1e-6, "max {hi:?} != {max:?}");
    }
}
