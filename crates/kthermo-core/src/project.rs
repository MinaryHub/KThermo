//! Portable `.kthermo` project file format (JSON) saving and restoring the complete
//! thermal engineering workspace: 3D FVM/CFD scene, heatsink & battery cold-plate params,
//! thermodynamic cycle & sweep config, heat-exchanger spec, ASHRAE psychrometrics, and
//! Kreate per-object thermal assignments.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::cycles::{CycleConfig, CycleSweepParam};
use crate::hx::{HeatExchangerSpec, HeatsinkParams};
use crate::materials::SolidMaterialId;
use crate::mesh3d::{BatteryColdplateSpec, ThermalScene3D};
use crate::ColormapKind;

pub const PROJECT_SCHEMA_VERSION: u32 = 2;

/// Per-object thermal properties assigned to a Kreate 3D CAD object by name (persisted across live syncs).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KreateThermalAssignment {
    pub material: SolidMaterialId,
    pub heat_power_w: f64,
    pub fixed_temperature_c: Option<f64>,
}

impl Default for KreateThermalAssignment {
    fn default() -> Self {
        Self {
            material: SolidMaterialId::Aluminum6063,
            heat_power_w: 0.0,
            fixed_temperature_c: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KThermoProject {
    pub schema_version: u32,
    pub name: String,
    pub scene_3d: ThermalScene3D,
    pub heatsink_params: HeatsinkParams,
    #[serde(default)]
    pub battery_spec: BatteryColdplateSpec,
    pub cycle_cfg: CycleConfig,
    pub sweep_param: CycleSweepParam,
    pub hx_spec: HeatExchangerSpec,
    pub psychro_tdb_c: f64,
    pub psychro_rh_pct: f64,
    pub psychro_t_coil_c: f64,
    pub psychro_bf: f64,
    pub psychro_flow_m3_s: f64,
    pub colormap: ColormapKind,
    #[serde(default)]
    pub kreate_assignments: BTreeMap<String, KreateThermalAssignment>,
}

/// Largest project file accepted on load.
const MAX_PROJECT_BYTES: u64 = 1024 * 1024 * 1024;

/// The file that `path` stands for once symbolic links are followed; it need not exist.
///
/// `canonicalize` would open the file. If another save replaces it at that moment, Windows reports
/// the location of the deleted file, a system folder that nobody can write to.
fn follow_links(path: &Path) -> std::path::PathBuf {
    let mut target = path.to_path_buf();
    for _ in 0..40 {
        match std::fs::read_link(&target) {
            Ok(next) => target = target.with_file_name("").join(next),
            Err(_) => break,
        }
    }
    target
}

fn with_path(what: &str, path: &Path) -> impl Fn(std::io::Error) -> std::io::Error {
    let what = format!("cannot {what} {}", path.display());
    move |e| std::io::Error::new(e.kind(), format!("{what}: {e}"))
}

/// Renames `from` over `to`.
///
/// Windows refuses this while another process, such as a virus scanner, a sync client or a second
/// KThermo, has either file open. That lasts for moments, but every new version of a file is
/// scanned again, so it is tried at short intervals for up to two seconds.
pub fn rename_over(from: &Path, to: &Path) -> std::io::Result<()> {
    use std::time::{Duration, Instant};
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let result = std::fs::rename(from, to);
        // Access denied, sharing violation, lock violation
        let in_use = cfg!(windows)
            && matches!(&result, Err(e) if matches!(e.raw_os_error(), Some(5 | 32 | 33)));
        if !in_use || Instant::now() >= deadline {
            return result.map_err(with_path("replace", to));
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Replaces `path` with `contents` crash-safely: a uniquely named sibling temp file is flushed to
/// disk and renamed over the target, so readers see either the old or the new file.
///
/// Symbolic links are followed (the linked file is updated, the link stays) and the permissions of
/// an existing file are kept.
pub fn write_file_atomic(path: &Path, contents: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);

    if std::fs::metadata(path).is_ok_and(|m| !m.is_file() && !m.is_dir()) {
        return std::fs::write(path, contents); // pipe or device: nothing to replace
    }
    let target = follow_links(path);
    if let Some(parent) = target.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(with_path("create", parent))?;
    }
    let name = target.file_name().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "path has no file name")
    })?;
    let mut tmp_name = std::ffi::OsString::from(".");
    tmp_name.push(name);
    tmp_name.push(format!(
        ".{}-{}.tmp",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let tmp = target.with_file_name(tmp_name);

    let write = || -> std::io::Result<()> {
        let mut file = std::fs::File::create(&tmp).map_err(with_path("create", &tmp))?;
        if let Ok(meta) = std::fs::metadata(&target) {
            // Before the contents are written: the copy must never be more readable
            std::fs::set_permissions(&tmp, meta.permissions())?;
        }
        file.write_all(contents)?;
        file.sync_all()?;
        drop(file);
        rename_over(&tmp, &target)
    };
    write().inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

pub fn save_project(path: &Path, project: &KThermoProject) -> anyhow::Result<()> {
    let json = serde_json::to_string_pretty(project)?;
    // NaN / infinity are written as `null`, which cannot be read back. Make sure that what is
    // about to replace the previous file can be opened again.
    if json.contains("null") {
        serde_json::from_str::<KThermoProject>(&json).map_err(|e| {
            anyhow::anyhow!(
                "계산 불가능한 값(NaN/무한대)이 있어 프로젝트를 저장하지 않았습니다: {e}"
            )
        })?;
    }
    write_file_atomic(path, json.as_bytes())?;
    Ok(())
}

pub fn load_project(path: &Path) -> anyhow::Result<KThermoProject> {
    #[derive(Deserialize)]
    struct Header {
        #[serde(default)]
        schema_version: u32,
    }

    let size = std::fs::metadata(path)?.len();
    if size > MAX_PROJECT_BYTES {
        anyhow::bail!("프로젝트 파일이 너무 큽니다 ({} MB)", size >> 20);
    }
    let text = std::fs::read_to_string(path)?;
    let text = text.strip_prefix('\u{FEFF}').unwrap_or(&text);
    // Checked first: a newer format may not match the structures below at all, and if it does,
    // saving it again would silently drop everything this version does not know.
    let header: Header = serde_json::from_str(text)?;
    if header.schema_version > PROJECT_SCHEMA_VERSION {
        anyhow::bail!(
            "더 최신 버전의 KThermo로 저장된 프로젝트입니다 (파일 형식 {}, 지원 {}). KThermo를 업데이트해 주세요.",
            header.schema_version,
            PROJECT_SCHEMA_VERSION
        );
    }
    let mut proj: KThermoProject = serde_json::from_str(text)?;
    for body in &mut proj.scene_3d.bodies {
        let mesh = &mut body.mesh;
        let n = mesh.positions.len();
        if mesh.indices.iter().flatten().any(|&i| i as usize >= n)
            || mesh.positions.iter().flatten().any(|v| !v.is_finite())
        {
            anyhow::bail!(
                "프로젝트 파일이 손상되었습니다: '{}' 부품의 메쉬",
                body.name
            );
        }
        if mesh.normals.len() != n {
            mesh.recompute_normals();
        }
    }
    Ok(proj)
}

/// Returns the default crash-recovery autosave path (`~/.kthermo/autosave.kthermo`).
pub fn autosave_path() -> std::path::PathBuf {
    let base = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    base.join(".kthermo").join("autosave.kthermo")
}

/// Atomically writes the current workspace state to the crash-recovery autosave slot.
pub fn write_autosave(project: &KThermoProject) -> anyhow::Result<std::path::PathBuf> {
    let p = autosave_path();
    save_project(&p, project)?;
    Ok(p)
}

/// Loads the crash-recovery autosave if present and valid.
pub fn load_autosave() -> Option<KThermoProject> {
    let p = autosave_path();
    if p.exists() {
        load_project(&p).ok()
    } else {
        None
    }
}

/// Entry stored in `~/.kthermo/recent_projects.json` for 1-click reopening in the Home Launcher.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecentProjectEntry {
    pub path: String,
    pub name: String,
    pub saved_unix: u64,
}

/// Returns the default recent-projects index path (`~/.kthermo/recent_projects.json`).
pub fn recent_projects_path() -> std::path::PathBuf {
    let base = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    base.join(".kthermo").join("recent_projects.json")
}

/// Loads up to 8 recently saved/opened projects from `index_path`.
pub fn load_recent_projects_at(index_path: &Path) -> Vec<RecentProjectEntry> {
    std::fs::read_to_string(index_path)
        .ok()
        .and_then(|s| serde_json::from_str::<Vec<RecentProjectEntry>>(&s).ok())
        .map(|mut entries| {
            entries.truncate(8);
            entries
        })
        .unwrap_or_default()
}

/// Loads up to 8 recently saved/opened projects from the default config directory.
pub fn load_recent_projects() -> Vec<RecentProjectEntry> {
    load_recent_projects_at(&recent_projects_path())
}

/// Deduplicates and prepends a project entry into `index_path` (keeping the newest 8), written atomically.
pub fn record_recent_project_at(index_path: &Path, project_path: &Path, name: &str) {
    let mut entries = load_recent_projects_at(index_path);
    // The next session may start in another working directory
    let path_str = std::path::absolute(project_path)
        .unwrap_or_else(|_| project_path.to_path_buf())
        .display()
        .to_string();
    entries.retain(|e| e.path != path_str);
    let saved_unix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    entries.insert(
        0,
        RecentProjectEntry {
            path: path_str,
            name: name.to_string(),
            saved_unix,
        },
    );
    entries.truncate(8);
    if let Ok(json) = serde_json::to_string_pretty(&entries) {
        let _ = write_file_atomic(index_path, json.as_bytes());
    }
}

/// Records a project path into the default recent-projects list.
pub fn record_recent_project(path: &Path, name: &str) {
    record_recent_project_at(&recent_projects_path(), path, name);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cycles::CycleKind;
    use crate::mesh3d::ThermalPreset3D;

    #[test]
    fn project_save_and_load_roundtrip() {
        let mut kreate_assignments = BTreeMap::new();
        kreate_assignments.insert(
            "CPU_Block".to_string(),
            KreateThermalAssignment {
                material: SolidMaterialId::CopperC10200,
                heat_power_w: 95.0,
                fixed_temperature_c: None,
            },
        );
        let proj = KThermoProject {
            schema_version: PROJECT_SCHEMA_VERSION,
            name: "Kreate Co-Design Test".into(),
            scene_3d: ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink),
            heatsink_params: HeatsinkParams::default(),
            battery_spec: BatteryColdplateSpec::default(),
            cycle_cfg: CycleConfig::preset(CycleKind::CombinedCycle),
            sweep_param: CycleSweepParam::PressureRatio,
            hx_spec: HeatExchangerSpec::default(),
            psychro_tdb_c: 32.0,
            psychro_rh_pct: 68.0,
            psychro_t_coil_c: 11.0,
            psychro_bf: 0.15,
            psychro_flow_m3_s: 1.2,
            colormap: ColormapKind::Ironbow,
            kreate_assignments,
        };
        let path = std::env::temp_dir().join("kthermo_roundtrip_test.kthermo");
        save_project(&path, &proj).expect("save project");
        let loaded = load_project(&path).expect("load project");
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded.name, "Kreate Co-Design Test");
        assert_eq!(loaded.cycle_cfg.kind, CycleKind::CombinedCycle);
        assert_eq!(
            loaded
                .kreate_assignments
                .get("CPU_Block")
                .map(|a| a.heat_power_w),
            Some(95.0)
        );
    }

    #[test]
    fn recent_projects_roundtrip_and_dedup() {
        let idx = std::env::temp_dir().join("kthermo_recent_projects_test.json");
        let _ = std::fs::remove_file(&idx);
        // Absolute on every platform, unlike "/tmp/a.kthermo"
        let [a, b] = ["a.kthermo", "b.kthermo"].map(|n| std::env::temp_dir().join(n));
        record_recent_project_at(&idx, &a, "Alpha");
        record_recent_project_at(&idx, &b, "Beta");
        record_recent_project_at(&idx, &a, "Alpha Updated");
        let list = load_recent_projects_at(&idx);
        let _ = std::fs::remove_file(&idx);
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].name, "Alpha Updated");
        assert_eq!(list[0].path, a.display().to_string());
        assert_eq!(list[1].name, "Beta");
    }

    fn sample_project(preset: ThermalPreset3D) -> KThermoProject {
        KThermoProject {
            schema_version: PROJECT_SCHEMA_VERSION,
            name: "P".into(),
            scene_3d: ThermalScene3D::from_preset(preset),
            heatsink_params: HeatsinkParams::default(),
            battery_spec: BatteryColdplateSpec::default(),
            cycle_cfg: CycleConfig::preset(CycleKind::CombinedCycle),
            sweep_param: CycleSweepParam::PressureRatio,
            hx_spec: HeatExchangerSpec::default(),
            psychro_tdb_c: 32.0,
            psychro_rh_pct: 68.0,
            psychro_t_coil_c: 11.0,
            psychro_bf: 0.15,
            psychro_flow_m3_s: 1.2,
            colormap: ColormapKind::Ironbow,
            kreate_assignments: BTreeMap::new(),
        }
    }

    fn test_dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("kthermo-proj-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn every_preset_survives_a_save_and_load_unchanged() {
        let dir = test_dir("presets");
        for preset in ThermalPreset3D::ALL {
            let proj = sample_project(preset);
            let path = dir.join("p.kthermo");
            save_project(&path, &proj).unwrap();
            let back = load_project(&path).unwrap();
            assert_eq!(
                serde_json::to_value(&proj).unwrap(),
                serde_json::to_value(&back).unwrap(),
                "{preset:?}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn saving_an_unreadable_state_keeps_the_previous_file() {
        // JSON has no NaN: it is written as `null`, and the project could never be opened again
        let dir = test_dir("nan");
        let path = dir.join("p.kthermo");
        let mut proj = sample_project(ThermalPreset3D::CpuFinnedHeatsink);
        save_project(&path, &proj).unwrap();
        let good = std::fs::read(&path).unwrap();
        proj.psychro_tdb_c = f64::NAN;
        assert!(save_project(&path, &proj).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), good);
        let names: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().collect();
        assert_eq!(names.len(), 1, "no temp files left behind");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn projects_from_a_newer_version_are_refused_instead_of_losing_data() {
        let dir = test_dir("schema");
        let path = dir.join("p.kthermo");
        let mut proj = sample_project(ThermalPreset3D::CpuFinnedHeatsink);
        proj.schema_version = PROJECT_SCHEMA_VERSION + 1;
        std::fs::write(&path, serde_json::to_string(&proj).unwrap()).unwrap();
        let err = load_project(&path).unwrap_err().to_string();
        assert!(
            err.contains(&(PROJECT_SCHEMA_VERSION + 1).to_string()),
            "{err}"
        );
        // Older schema versions keep loading
        proj.schema_version = 1;
        std::fs::write(&path, serde_json::to_string(&proj).unwrap()).unwrap();
        assert!(load_project(&path).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn damaged_meshes_are_rejected_and_bom_is_accepted() {
        let dir = test_dir("mesh");
        let path = dir.join("p.kthermo");
        let proj = sample_project(ThermalPreset3D::CpuFinnedHeatsink);

        let mut bad = proj.clone();
        bad.scene_3d.bodies[0].mesh.indices[0] = [0, 1, 4_000_000_000];
        std::fs::write(&path, serde_json::to_string(&bad).unwrap()).unwrap();
        assert!(load_project(&path).is_err(), "index out of range");

        let mut bad = proj.clone();
        bad.scene_3d.bodies[0].mesh.normals.truncate(1);
        std::fs::write(&path, serde_json::to_string(&bad).unwrap()).unwrap();
        let m = &load_project(&path).unwrap().scene_3d.bodies[0].mesh;
        assert_eq!(m.normals.len(), m.positions.len());

        // Notepad and some sync tools prepend a byte order mark
        let text = format!("\u{FEFF}{}", serde_json::to_string(&proj).unwrap());
        std::fs::write(&path, text).unwrap();
        assert!(load_project(&path).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_saves_never_mix_their_contents() {
        let dir = test_dir("race");
        let path = dir.join("p.kthermo");
        std::thread::scope(|s| {
            for t in 0..4 {
                let path = &path;
                s.spawn(move || {
                    let mut p = sample_project(ThermalPreset3D::CpuFinnedHeatsink);
                    p.name = format!("writer-{t}").repeat(1 + t * 50);
                    for _ in 0..40 {
                        save_project(path, &p).unwrap();
                        load_project(path).unwrap();
                    }
                });
            }
        });
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn saving_through_a_symlink_updates_the_linked_file() {
        let dir = test_dir("link");
        let (real, link) = (dir.join("real.kthermo"), dir.join("link.kthermo"));
        let mut p = sample_project(ThermalPreset3D::CpuFinnedHeatsink);
        save_project(&real, &p).unwrap();
        std::os::unix::fs::symlink(&real, &link).unwrap();
        p.name = "via link".into();
        save_project(&link, &p).unwrap();
        assert!(std::fs::symlink_metadata(&link).unwrap().is_symlink());
        assert_eq!(load_project(&real).unwrap().name, "via link");

        // A relative link to a link, and a link whose file does not exist yet
        let (chain, new) = (dir.join("chain.kthermo"), dir.join("new.kthermo"));
        std::os::unix::fs::symlink("link.kthermo", &chain).unwrap();
        p.name = "via chain".into();
        save_project(&chain, &p).unwrap();
        assert_eq!(load_project(&real).unwrap().name, "via chain");
        std::os::unix::fs::symlink("later/file.kthermo", &new).unwrap();
        save_project(&new, &p).unwrap();
        assert!(std::fs::symlink_metadata(&new).unwrap().is_symlink());
        assert!(load_project(&dir.join("later/file.kthermo")).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn devices_behind_a_link_are_written_to_and_not_replaced() {
        let dir = test_dir("device");
        let link = dir.join("null");
        std::os::unix::fs::symlink("/dev/null", &link).unwrap();
        write_file_atomic(&link, b"x").unwrap();
        assert!(std::fs::symlink_metadata(&link).unwrap().is_symlink());
        assert_eq!(std::fs::read(&link).unwrap(), b"");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn recent_projects_store_absolute_paths() {
        let dir = test_dir("recent");
        let idx = dir.join("recent.json");
        record_recent_project_at(&idx, Path::new("relative.kthermo"), "R");
        let list = load_recent_projects_at(&idx);
        assert!(Path::new(&list[0].path).is_absolute(), "{}", list[0].path);
        // A hand-edited or damaged index must not flood the launcher
        let many: Vec<_> = (0..50)
            .map(|i| RecentProjectEntry {
                path: format!("/p{i}"),
                name: String::new(),
                saved_unix: 0,
            })
            .collect();
        std::fs::write(&idx, serde_json::to_string(&many).unwrap()).unwrap();
        assert_eq!(load_recent_projects_at(&idx).len(), 8);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
