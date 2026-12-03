//! Bilingual Korean / English strings and beginner-friendly engineering tooltips.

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

    pub fn effective_h(self) -> f64 {
        match self {
            Self::NaturalStillAir => 8.5,
            Self::QuietFan => 28.0,
            Self::StandardCoolingFan => 52.0,
            Self::HighSpeedServerFan => 115.0,
            Self::LiquidWaterJacket => 1850.0,
        }
    }
}
