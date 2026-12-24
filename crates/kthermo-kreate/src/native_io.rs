//! Native `.kreate` scene container & extended 3D CAD/mesh importer powered by `kreate-io` & `kreate-scene`.
//!
//! Enables KThermo (on Desktop AND Android) to:
//! - Open `.kreate` native files offline without needing a running Kreate socket
//! - Open `.glb`, `.gltf`, `.3mf`, `.ply`, `.fbx`, `.step`, `.stl`, `.obj` directly via `kreate-io`
//! - Parse lossless binary `.glb` snapshots exported by Kreate's local `"export"` bridge RPC
//! - Convert `kreate_scene::Document` world-space meshes into `kthermo_core::mesh3d::BodyPart`s
//! - Build colored 3D streamtube meshes for pushing CFD/heat-flux streamlines back into Kreate.

use std::collections::BTreeMap;
use std::path::Path;

use kreate_io::ir::ImportScene;
use kreate_math::Vec3;
use kreate_mesh::attribute::names;
use kreate_mesh::MeshData;
use kreate_scene::Document;
use kthermo_core::materials::SolidMaterialId;
use kthermo_core::mesh3d::{BodyPart, TriMesh};
use kthermo_core::project::KreateThermalAssignment;

use crate::bridge_client::{assign_thermal_loads, KreateObjectSummary};

/// Returns `true` if `name` is a KThermo-generated visualization helper inside a Kreate scene.
pub fn is_kthermo_helper_object(name: &str) -> bool {
    name.starts_with("KThermo_Hotspot_")
        || name.starts_with("KThermo_Coldspot_")
        || name.starts_with("KThermo_Thermal_Overlay")
        || name.starts_with("KThermo_Flow_Overlay")
        || name.starts_with("KThermo_Topology_")
        || name.starts_with("KThermo_Warpage_")
        || is_imported_overlay(name)
}

/// Whether this is a coloured mesh written by `export_thermal_glb`: that is the name Kreate gives
/// every heat map, warpage, topology and flow overlay it imports (`.001` and so on when repeated).
fn is_imported_overlay(name: &str) -> bool {
    name.strip_prefix("ThermalFieldMesh")
        .is_some_and(|rest| rest.chars().all(|c| c == '.' || c.is_ascii_digit()))
}

/// Returns `true` for extensions that should be routed through `kreate-io` native loader.
pub fn is_kreate_native_extension(path: &Path) -> bool {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    matches!(
        ext.as_str(),
        "kreate" | "glb" | "gltf" | "3mf" | "ply" | "fbx"
    )
}

/// The positions of a mesh. `MeshData::positions` panics when a damaged file gave them another type.
fn positions_of(mesh: &MeshData) -> Option<&[Vec3]> {
    mesh.attributes().get_f32x3(names::POSITION)
}

/// Summarizes all mesh objects inside a `kreate_scene::Document` (in world-space dimensions).
pub fn summaries_from_kreate_document(doc: &Document) -> Vec<KreateObjectSummary> {
    let mut out = Vec::new();
    for (id, obj) in doc.objects() {
        if is_kthermo_helper_object(&obj.name) {
            continue;
        }
        let Some(mesh_id) = obj.mesh() else {
            continue;
        };
        let Some(mesh) = doc.mesh(mesh_id) else {
            continue;
        };
        let Some(positions) = positions_of(mesh).filter(|p| !p.is_empty()) else {
            continue;
        };
        let world = doc.world_transform(id);
        let mut mn = [f64::INFINITY; 3];
        let mut mx = [f64::NEG_INFINITY; 3];
        for p in positions {
            let wp = world.transform_point3(p.as_dvec3());
            mn[0] = mn[0].min(wp.x);
            mn[1] = mn[1].min(wp.y);
            mn[2] = mn[2].min(wp.z);
            mx[0] = mx[0].max(wp.x);
            mx[1] = mx[1].max(wp.y);
            mx[2] = mx[2].max(wp.z);
        }
        let dims = [
            (mx[0] - mn[0]).max(0.0),
            (mx[1] - mn[1]).max(0.0),
            (mx[2] - mn[2]).max(0.0),
        ];
        let loc = [
            0.5 * (mn[0] + mx[0]),
            0.5 * (mn[1] + mx[1]),
            0.5 * (mn[2] + mx[2]),
        ];
        let tri = mesh.triangulate();
        out.push(KreateObjectSummary {
            name: obj.name.clone(),
            kind: "mesh".to_string(),
            selected: false,
            dimensions_m: dims,
            location_m: loc,
            vertex_count: positions.len(),
            face_count: tri.indices.len() / 3,
        });
    }
    out
}

/// Converts all (or filtered) mesh objects in a `kreate_scene::Document` into KThermo `BodyPart`s
/// with exact world-space coordinates and preserved per-object thermal assignments.
pub fn bodies_from_kreate_document(
    doc: &Document,
    filter_names: Option<&[String]>,
    default_material: SolidMaterialId,
    assignments: &BTreeMap<String, KreateThermalAssignment>,
) -> Result<Vec<BodyPart>, String> {
    let wanted = |name: &str| filter_names.is_none_or(|f| f.iter().any(|n| n == name));
    // An overlay among other objects is a picture of the last result, but a file that holds nothing
    // else was opened to be the model.
    let only_overlays = doc
        .objects()
        .all(|(_, o)| o.mesh().is_none() || is_kthermo_helper_object(&o.name));
    let mut raw_parts: Vec<(String, TriMesh)> = Vec::new();
    for (id, obj) in doc.objects() {
        let skipped = is_kthermo_helper_object(&obj.name)
            && !(only_overlays && is_imported_overlay(&obj.name));
        if skipped || !wanted(&obj.name) {
            continue;
        }
        let Some(mesh) = obj.mesh().and_then(|m| doc.mesh(m)) else {
            continue;
        };
        let damaged = || {
            format!(
                "'{}' 메쉬가 손상되었습니다 (잘못된 좌표 또는 정점 번호)",
                obj.name
            )
        };
        let world = doc.world_transform(id);
        let positions: Vec<[f32; 3]> = positions_of(mesh)
            .ok_or_else(damaged)?
            .iter()
            .map(|p| world.transform_point3(p.as_dvec3()).as_vec3().to_array())
            .collect();
        let mut indices: Vec<[u32; 3]> = mesh.triangulate().indices.as_chunks::<3>().0.to_vec();
        if indices.is_empty() {
            continue;
        }
        if positions.iter().flatten().any(|c| !c.is_finite())
            || indices
                .iter()
                .flatten()
                .any(|&i| i as usize >= positions.len())
        {
            return Err(damaged());
        }
        // A mirrored object would come out with its faces turned inside.
        if world.matrix3.determinant() < 0.0 {
            for t in &mut indices {
                t.swap(1, 2);
            }
        }
        let mut tm = TriMesh {
            positions,
            normals: Vec::new(),
            indices,
        };
        tm.recompute_normals();
        raw_parts.push((obj.name.clone(), tm));
    }

    if raw_parts.is_empty() {
        return Err("Kreate 문서에서 유효한 3D 메쉬 오브젝트를 찾지 못했습니다".into());
    }
    Ok(assign_thermal_loads(
        raw_parts,
        default_material,
        assignments,
    ))
}

/// Parses a `.kreate` container or standard CAD/3D mesh bytes (`.glb`/`.gltf`/`.3mf`/`.ply`/`.fbx`/`.step`/`.stl`/`.obj`)
/// into a `kreate_scene::Document`.
pub fn parse_kreate_or_cad_document(filename: &str, bytes: &[u8]) -> Result<Document, String> {
    let path = Path::new(filename);
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Imported");

    if ext == "kreate" {
        let loaded = kreate_io::container::read_slice(bytes)
            .map_err(|e| format!(".kreate 파일 읽기 실패: {e}"))?;
        return Ok(loaded.document);
    }

    let text = || String::from_utf8_lossy(bytes).into_owned();
    let scene: ImportScene = match ext.as_str() {
        "glb" | "gltf" => kreate_io::gltf_import::parse_gltf(bytes, &Default::default())
            .map_err(|e| format!("glTF/GLB 파싱 실패: {e}"))?,
        "3mf" => kreate_io::threemf::parse_3mf(bytes).map_err(|e| format!("3MF 파싱 실패: {e}"))?,
        "ply" => {
            kreate_io::ply::parse_ply(bytes, stem).map_err(|e| format!("PLY 파싱 실패: {e}"))?
        }
        "fbx" => {
            kreate_io::parse_fbx(bytes, &|_| None).map_err(|e| format!("FBX 파싱 실패: {e}"))?
        }
        "step" | "stp" => kreate_io::step_read::parse_step(&text(), stem)
            .map_err(|e| format!("STEP 파싱 실패: {e}"))?,
        "stl" => {
            let mut s = kreate_io::stl::parse_stl(bytes, &Default::default())
                .map_err(|e| format!("STL 파싱 실패: {e}"))?;
            if let Some(m) = s.meshes.first_mut() {
                if m.name.is_empty() || m.name == "Mesh" {
                    m.name = stem.to_string();
                }
            }
            s
        }
        "obj" => kreate_io::obj::parse_obj(&text(), Default::default())
            .map_err(|e| format!("OBJ 파싱 실패: {e}"))?,
        other => {
            return Err(format!(
                "지원하지 않는 Kreate/CAD 확장자입니다: .{other} (.kreate, .glb, .gltf, .3mf, .ply, .fbx, .step, .stl, .obj 지원)"
            ));
        }
    };

    let mut doc = Document::new();
    let _ = kreate_io::build::build_into(&scene, &mut doc);
    Ok(doc)
}

/// Loads a `.kreate` or extended CAD file from raw bytes into KThermo `BodyPart`s.
pub fn load_kreate_or_cad_bytes(
    filename: &str,
    bytes: &[u8],
    filter_names: Option<&[String]>,
    default_material: SolidMaterialId,
    assignments: &BTreeMap<String, KreateThermalAssignment>,
) -> Result<Vec<BodyPart>, String> {
    // The parsers check what they read, but a file they do not foresee must not end the program.
    std::panic::catch_unwind(|| {
        let doc = parse_kreate_or_cad_document(filename, bytes)?;
        bodies_from_kreate_document(&doc, filter_names, default_material, assignments)
    })
    .unwrap_or_else(|_| Err(format!("손상된 파일이라 읽을 수 없습니다: {filename}")))
}

/// Loads a `.kreate` or extended CAD file from disk into KThermo `BodyPart`s.
pub fn load_kreate_or_cad_file(
    path: &Path,
    default_material: SolidMaterialId,
    assignments: &BTreeMap<String, KreateThermalAssignment>,
) -> Result<Vec<BodyPart>, String> {
    let bytes =
        std::fs::read(path).map_err(|e| format!("파일 읽기 실패 ({}): {e}", path.display()))?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("scene.kreate");
    load_kreate_or_cad_bytes(name, &bytes, None, default_material, assignments)
}

/// Converts colored 3D polylines `(position, rgb)` into a clean 6-sided polygonal streamtube mesh
/// with per-vertex colors, ready for binary `.glb` export straight into Kreate!
pub fn build_colored_streamtube_mesh(
    polylines: &[Vec<([f32; 3], [f32; 3])>],
    radius: f32,
) -> (TriMesh, Vec<[f32; 3]>) {
    const SIDES: usize = 6;
    let r = radius.max(1e-4);
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut colors: Vec<[f32; 3]> = Vec::new();
    let mut indices: Vec<[u32; 3]> = Vec::new();

    for line in polylines {
        if line.len() < 2 {
            continue;
        }
        let base_ring_start = positions.len() as u32;
        let mut valid_rings = 0u32;

        for (i, &(p, col)) in line.iter().enumerate() {
            let prev = if i > 0 { line[i - 1].0 } else { p };
            let next = if i + 1 < line.len() { line[i + 1].0 } else { p };
            let mut t = [next[0] - prev[0], next[1] - prev[1], next[2] - prev[2]];
            let t_len = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
            if t_len < 1e-8 {
                t = [0.0, 0.0, 1.0];
            } else {
                t = [t[0] / t_len, t[1] / t_len, t[2] / t_len];
            }
            // Orthonormal frame (u, v) perpendicular to tangent t
            let ref_up = if t[2].abs() < 0.9 {
                [0.0f32, 0.0, 1.0]
            } else {
                [1.0f32, 0.0, 0.0]
            };
            let mut u = cross3(t, ref_up);
            let u_len = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt().max(1e-8);
            u = [u[0] / u_len, u[1] / u_len, u[2] / u_len];
            let v = cross3(t, u);

            // Slight taper near head/tail for sleek CAD streamline look
            let end_taper = if i == 0 || i + 1 == line.len() {
                0.65
            } else {
                1.0
            };
            let rr = r * end_taper;

            for s in 0..SIDES {
                let ang = (s as f32) * std::f32::consts::TAU / (SIDES as f32);
                let ca = ang.cos();
                let sa = ang.sin();
                positions.push([
                    p[0] + rr * (ca * u[0] + sa * v[0]),
                    p[1] + rr * (ca * u[1] + sa * v[1]),
                    p[2] + rr * (ca * u[2] + sa * v[2]),
                ]);
                colors.push(col);
            }
            valid_rings += 1;
        }

        for ring in 0..valid_rings.saturating_sub(1) {
            let a0 = base_ring_start + ring * SIDES as u32;
            let b0 = base_ring_start + (ring + 1) * SIDES as u32;
            for s in 0..SIDES as u32 {
                let sn = (s + 1) % SIDES as u32;
                indices.push([a0 + s, b0 + s, b0 + sn]);
                indices.push([a0 + s, b0 + sn, a0 + sn]);
            }
        }
    }

    let mut mesh = TriMesh {
        positions,
        normals: Vec::new(),
        indices,
    };
    mesh.recompute_normals();
    (mesh, colors)
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
