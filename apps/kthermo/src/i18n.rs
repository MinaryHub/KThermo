//! Bilingual Korean / English strings and beginner-friendly engineering tooltips.

use kthermo_core::mesh3d::ThermalScene3D;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Lang {
    Ko,
    En,
}

impl Lang {
    #[inline]
    pub fn pick<'a>(self, ko: &'a str, en: &'a str) -> &'a str {
        match self {
            Lang::Ko => ko,
            Lang::En => en,
        }
    }
}

/// Colour map name; the Korean remark in brackets is left out in English.
pub fn colormap_label(lang: Lang, map: kthermo_core::ColormapKind) -> &'static str {
    let label = map.label();
    match lang {
        Lang::Ko => label,
        Lang::En => label.split(" (").next().unwrap_or(label),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum UxLevel {
    Beginner,
    Expert,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkspaceTab {
    Thermal3D,
    Cycles,
    PropsAndHx,
    KreateMcp,
    CommercialCae,
}

impl WorkspaceTab {
    pub fn label(self, lang: Lang) -> &'static str {
        match self {
            Self::Thermal3D => lang.pick("3D 열전달", "3D Thermal"),
            Self::Cycles => lang.pick("사이클 · 선도", "Cycles"),
            Self::PropsAndHx => lang.pick("물성 · 열교환기", "EOS & HX"),
            Self::KreateMcp => lang.pick("Kreate · MCP", "Kreate & MCP"),
            Self::CommercialCae => lang.pick("상용 CAE · 최적화", "Enterprise CAE"),
        }
    }

    pub fn short_label(self, lang: Lang) -> &'static str {
        match self {
            Self::Thermal3D => lang.pick("3D 열해석", "3D FEA"),
            Self::Cycles => lang.pick("사이클", "Cycles"),
            Self::PropsAndHx => lang.pick("물성·HX", "Props"),
            Self::KreateMcp => lang.pick("Kreate", "Kreate"),
            Self::CommercialCae => lang.pick("CAE·최적", "CAE Opt"),
        }
    }
}

/// Friendly cooling presets for beginners that translate intuitive airflow descriptions into physical `h` [W/(m^2·K)].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CoolingEnvironmentPreset {
    NaturalStillAir,
    QuietFan,
    StandardCoolingFan,
    HighSpeedServerFan,
    LiquidWaterJacket,
}

impl CoolingEnvironmentPreset {
    pub const ALL: [Self; 5] = [
        Self::NaturalStillAir,
        Self::QuietFan,
        Self::StandardCoolingFan,
        Self::HighSpeedServerFan,
        Self::LiquidWaterJacket,
    ];

    pub fn label(self, lang: Lang) -> &'static str {
        match self {
            Self::NaturalStillAir => lang.pick(
                "무풍 자연대류 (실내 공기)",
                "Natural Convection (Still Air)",
            ),
            Self::QuietFan => lang.pick("저소음 쿨링팬 (풍속 1.2 m/s)", "Quiet Fan (1.2 m/s Air)"),
            Self::StandardCoolingFan => {
                lang.pick("일반 공랭 팬 (풍속 2.8 m/s)", "Standard Fan (2.8 m/s Air)")
            }
            Self::HighSpeedServerFan => lang.pick(
                "고속 서버 블로워 (풍속 6.5 m/s)",
                "Server Blower (6.5 m/s Air)",
            ),
            Self::LiquidWaterJacket => lang.pick(
                "수냉 워터블록/자켓 (유속 1.0 m/s)",
                "Water Cooling Jacket (1.0 m/s)",
            ),
        }
    }

    pub fn short_label(self, lang: Lang) -> &'static str {
        match self {
            Self::NaturalStillAir => lang.pick("○ 무풍 자연대류", "○ Still Air"),
            Self::QuietFan => lang.pick("● 저소음 팬", "● Quiet Fan"),
            Self::StandardCoolingFan => lang.pick("🌀 일반 공랭팬", "🌀 Std Fan"),
            Self::HighSpeedServerFan => lang.pick("⚡ 서버 블로워", "⚡ Server Fan"),
            Self::LiquidWaterJacket => lang.pick("❄ 수냉 블록", "❄ Water Block"),
        }
    }

    pub fn effective_h(self) -> f64 {
        match self {
            Self::NaturalStillAir => 8.5,
            Self::QuietFan => 28.0,
            Self::StandardCoolingFan => 52.0,
            Self::HighSpeedServerFan => 115.0,
            Self::LiquidWaterJacket => 1850.0,
        }
    }

    pub fn whitebox_badge(self) -> &'static str {
        match self {
            Self::NaturalStillAir => "h = 8.5 W/m²K",
            Self::QuietFan => "h = 28 W/m²K (≈1.2 m/s)",
            Self::StandardCoolingFan => "h = 52 W/m²K (≈2.8 m/s)",
            Self::HighSpeedServerFan => "h = 115 W/m²K (≈6.5 m/s)",
            Self::LiquidWaterJacket => "h = 1850 W/m²K (H₂O)",
        }
    }

    pub fn from_h(h: f64) -> Self {
        if h < 16.0 {
            Self::NaturalStillAir
        } else if h < 38.0 {
            Self::QuietFan
        } else if h < 80.0 {
            Self::StandardCoolingFan
        } else if h < 450.0 {
            Self::HighSpeedServerFan
        } else {
            Self::LiquidWaterJacket
        }
    }
}

/// Real-world thermal interface contact condition presets mapped transparently to `R''_c [mm²·K/W]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContactConditionPreset {
    SolderedSintered,
    StandardThermalPaste,
    SiliconeThermalPad,
    DryBoltedMetal,
}

impl ContactConditionPreset {
    pub const ALL: [Self; 4] = [
        Self::SolderedSintered,
        Self::StandardThermalPaste,
        Self::SiliconeThermalPad,
        Self::DryBoltedMetal,
    ];

    pub fn label(self, lang: Lang) -> &'static str {
        match self {
            Self::SolderedSintered => lang.pick("납땜 · 은소결 접합", "Soldered / Sintered"),
            Self::StandardThermalPaste => lang.pick("서멀구리스 도포(표준)", "Thermal Paste (Std)"),
            Self::SiliconeThermalPad => lang.pick("실리콘 서멀패드 부착", "Thermal Gap Pad"),
            Self::DryBoltedMetal => lang.pick("맨금속 나사 체결(건조)", "Bare Bolted Metal"),
        }
    }

    pub fn rc_mm2_k_w(self) -> f64 {
        match self {
            Self::SolderedSintered => 3.0,
            Self::StandardThermalPaste => 25.0,
            Self::SiliconeThermalPad => 120.0,
            Self::DryBoltedMetal => 250.0,
        }
    }

    pub fn whitebox_badge(self) -> &'static str {
        match self {
            Self::SolderedSintered => "R''_c = 3 mm²K/W",
            Self::StandardThermalPaste => "R''_c = 25 mm²K/W",
            Self::SiliconeThermalPad => "R''_c = 120 mm²K/W",
            Self::DryBoltedMetal => "R''_c = 250 mm²K/W",
        }
    }

    pub fn from_rc_mm2(rc_mm2: f64) -> Self {
        if rc_mm2 <= 10.0 {
            Self::SolderedSintered
        } else if rc_mm2 <= 65.0 {
            Self::StandardThermalPaste
        } else if rc_mm2 <= 175.0 {
            Self::SiliconeThermalPad
        } else {
            Self::DryBoltedMetal
        }
    }
}

/// Real-world surface finish / radiation presets mapped to nonlinear `T^4` radiation & surface emissivity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SurfaceFinishPreset {
    BlackAnodizedHeatsink,
    PaintedOrPlasticCase,
    PolishedMachinedMetal,
    IgnoreRadiation,
}

impl SurfaceFinishPreset {
    pub const ALL: [Self; 4] = [
        Self::BlackAnodizedHeatsink,
        Self::PaintedOrPlasticCase,
        Self::PolishedMachinedMetal,
        Self::IgnoreRadiation,
    ];

    pub fn label(self, lang: Lang) -> &'static str {
        match self {
            Self::BlackAnodizedHeatsink => lang.pick("흑색 아노다이징 방열판", "Black Anodized"),
            Self::PaintedOrPlasticCase => {
                lang.pick("도장 금속 · 플라스틱 케이스", "Painted / Plastic")
            }
            Self::PolishedMachinedMetal => {
                lang.pick("광택 가공 알루미늄/구리", "Polished Bare Metal")
            }
            Self::IgnoreRadiation => lang.pick("복사 열전달 무시", "Ignore Radiation"),
        }
    }

    pub fn emissivity(self) -> Option<f64> {
        match self {
            Self::BlackAnodizedHeatsink => Some(0.88),
            Self::PaintedOrPlasticCase => Some(0.92),
            Self::PolishedMachinedMetal => Some(0.09),
            Self::IgnoreRadiation => None,
        }
    }

    pub fn whitebox_badge(self) -> &'static str {
        match self {
            Self::BlackAnodizedHeatsink => "ε = 0.88 · T⁴ ON",
            Self::PaintedOrPlasticCase => "ε = 0.92 · T⁴ ON",
            Self::PolishedMachinedMetal => "ε = 0.09 · T⁴ ON",
            Self::IgnoreRadiation => "T⁴ OFF",
        }
    }

    /// Gives every part this finish and leaves its other properties alone.
    pub fn apply_to(self, scene: &mut ThermalScene3D) {
        scene.enable_radiation = self.emissivity().is_some();
        let Some(eps) = self.emissivity() else {
            return;
        };
        for b in &mut scene.bodies {
            let mut m = b.effective_material();
            if m.emissivity != eps {
                m.emissivity = eps;
                b.custom_material = Some(m);
            }
        }
    }

    /// The finish the scene really has, or `None` if the parts use their own emissivities.
    pub fn of_scene(scene: &ThermalScene3D) -> Option<Self> {
        if !scene.enable_radiation {
            return Some(Self::IgnoreRadiation);
        }
        let first = scene.bodies.first()?.effective_material().emissivity;
        let uniform = scene
            .bodies
            .iter()
            .all(|b| b.effective_material().emissivity == first);
        Self::ALL
            .into_iter()
            .find(|f| uniform && f.emissivity() == Some(first))
    }
}

/// Beginner 1-tap solver accuracy vs speed presets mapped 1:1 to `scene_3d.grid_resolution`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SolverAccuracyPreset {
    FastExplore,
    StandardDesign,
    HighPrecisionVerify,
}

impl SolverAccuracyPreset {
    pub const ALL: [Self; 3] = [
        Self::FastExplore,
        Self::StandardDesign,
        Self::HighPrecisionVerify,
    ];

    pub fn label(self, lang: Lang) -> &'static str {
        match self {
            Self::FastExplore => lang.pick("⚡ 빠른 탐색", "⚡ Fast"),
            Self::StandardDesign => lang.pick("🎯 표준 설계", "🎯 Standard"),
            Self::HighPrecisionVerify => lang.pick("🔬 정밀 검증", "🔬 Precision"),
        }
    }

    pub fn grid_resolution(self) -> usize {
        match self {
            Self::FastExplore => 22,
            Self::StandardDesign => 32,
            Self::HighPrecisionVerify => 46,
        }
    }

    pub fn whitebox_badge(self) -> &'static str {
        match self {
            Self::FastExplore => "22³ FVM",
            Self::StandardDesign => "32³ FVM",
            Self::HighPrecisionVerify => "46³ FVM",
        }
    }

    pub fn from_grid_res(n: usize) -> Self {
        if n <= 25 {
            Self::FastExplore
        } else if n <= 38 {
            Self::StandardDesign
        } else {
            Self::HighPrecisionVerify
        }
    }
}

/// Real-world turbomachinery / compressor efficiency presets for Beginner Cycle analysis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CycleMachineGradePreset {
    CompactStandard,
    HighEfficiencyIndustrial,
    IdealReversible,
}

impl CycleMachineGradePreset {
    pub const ALL: [Self; 3] = [
        Self::CompactStandard,
        Self::HighEfficiencyIndustrial,
        Self::IdealReversible,
    ];

    pub fn label(self, lang: Lang) -> &'static str {
        match self {
            Self::CompactStandard => lang.pick("소형 · 일반 기기", "Standard Machine"),
            Self::HighEfficiencyIndustrial => {
                lang.pick("고효율 대형 발전 · 항공급", "High-Eff Utility/Aero")
            }
            Self::IdealReversible => lang.pick("이상 가역 사이클", "Ideal Reversible"),
        }
    }

    pub fn eta_pair(self) -> (f64, f64) {
        match self {
            Self::CompactStandard => (0.82, 0.80),
            Self::HighEfficiencyIndustrial => (0.90, 0.88),
            Self::IdealReversible => (1.0, 1.0),
        }
    }

    pub fn whitebox_badge(self) -> &'static str {
        match self {
            Self::CompactStandard => "η_t=82% · η_c=80%",
            Self::HighEfficiencyIndustrial => "η_t=90% · η_c=88%",
            Self::IdealReversible => "η_s = 100%",
        }
    }

    pub fn from_eta(eta_t: f64) -> Self {
        if eta_t >= 0.97 {
            Self::IdealReversible
        } else if eta_t >= 0.86 {
            Self::HighEfficiencyIndustrial
        } else {
            Self::CompactStandard
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kthermo_core::hx::HeatsinkParams;
    use kthermo_core::solver3d::solve_thermal_3d;

    #[test]
    fn surface_finish_reaches_the_solver_and_is_shown_as_it_is() {
        let mut sc = ThermalScene3D::from_heatsink(&HeatsinkParams::default());
        let k_before = sc.bodies[2].effective_material().k_300_w_m_k;
        assert_eq!(SurfaceFinishPreset::of_scene(&sc), None);
        let mut peak = |f: SurfaceFinishPreset| {
            f.apply_to(&mut sc);
            assert_eq!(SurfaceFinishPreset::of_scene(&sc), Some(f));
            solve_thermal_3d(&sc).unwrap().t_max_k
        };
        let black = peak(SurfaceFinishPreset::BlackAnodizedHeatsink);
        let polished = peak(SurfaceFinishPreset::PolishedMachinedMetal);
        let none = peak(SurfaceFinishPreset::IgnoreRadiation);
        assert!(polished > black + 2.0, "black {black}, polished {polished}");
        assert!(none > polished);
        assert_eq!(sc.bodies[2].effective_material().k_300_w_m_k, k_before);
    }
}
