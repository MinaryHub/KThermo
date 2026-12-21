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

pub fn save_project(path: &Path, project: &KThermoProject) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let json = serde_json::to_string_pretty(project)?;
    // Crash-safe atomic temp write + rename
    let tmp = path.with_extension("kthermo.tmp");
    std::fs::write(&tmp, json)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

pub fn load_project(path: &Path) -> anyhow::Result<KThermoProject> {
    let text = std::fs::read_to_string(path)?;
    let proj: KThermoProject = serde_json::from_str(&text)?;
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
        .unwrap_or_default()
}

/// Loads up to 8 recently saved/opened projects from the default config directory.
pub fn load_recent_projects() -> Vec<RecentProjectEntry> {
    load_recent_projects_at(&recent_projects_path())
}

/// Deduplicates and prepends a project entry into `index_path` (keeping the newest 8), written atomically.
pub fn record_recent_project_at(index_path: &Path, project_path: &Path, name: &str) {
    let mut entries = load_recent_projects_at(index_path);
    let path_str = project_path.display().to_string();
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
    if let Some(parent) = index_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    if let Ok(json) = serde_json::to_string_pretty(&entries) {
        let tmp = index_path.with_extension("json.tmp");
        if std::fs::write(&tmp, json).is_ok() {
            let _ = std::fs::rename(&tmp, index_path);
        }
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
        record_recent_project_at(&idx, Path::new("/tmp/a.kthermo"), "Alpha");
        record_recent_project_at(&idx, Path::new("/tmp/b.kthermo"), "Beta");
        record_recent_project_at(&idx, Path::new("/tmp/a.kthermo"), "Alpha Updated");
        let list = load_recent_projects_at(&idx);
        let _ = std::fs::remove_file(&idx);
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].name, "Alpha Updated");
        assert_eq!(list[0].path, "/tmp/a.kthermo");
        assert_eq!(list[1].name, "Beta");
    }
}
