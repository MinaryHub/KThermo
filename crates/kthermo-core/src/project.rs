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
}
