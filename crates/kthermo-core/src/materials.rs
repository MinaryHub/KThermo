//! Engineering solid thermal & thermo-elastic material database with:
//! - Temperature-dependent `k(T)`
//! - Orthotropic Z-direction anisotropy (`k_z / k_xy` for multi-layer PCBs, graphite spreaders, battery jellyrolls, heat pipes & vapor chambers)
//! - Phase-Change Material (PCM) latent heat effective-heat-capacity enthalpy method (`ParaffinPcm55`)
//! - Two-phase Heat Pipe & Vapor Chamber super-conductive equivalent models (`CopperHeatPipe`, `VaporChamberCu`)

use serde::{Deserialize, Serialize};

fn default_anisotropy() -> f64 {
    1.0
}

fn default_melt_band() -> f64 {
    4.0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SolidMaterialId {
    CopperC10200,
    Aluminum6061,
    Aluminum6063,
    Stainless304,
    CarbonSteel1020,
    TitaniumTi64,
    SiliconDie,
    SiliconCarbide,
    Fr4Pcb,
    PcbMultiLayerCu,
    GraphiteSpreader,
    LithiumIonCell,
    ParaffinPcm55,
    CopperHeatPipe,
    VaporChamberCu,
    AluminaCeramic,
    ThermalPasteTim,
    BorosilicateGlass,
    MineralInsulation,
    AbsPlastic,
    Inconel718,
    YszTbc,
    Custom,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MaterialCategory {
    HeatSinkMetal,
    ThermalInterface,
    ElectronicsAndCell,
    HighTempAndStructural,
    InsulatorAndCase,
}

impl MaterialCategory {
    pub const ALL: [MaterialCategory; 5] = [
        Self::HeatSinkMetal,
        Self::ThermalInterface,
        Self::ElectronicsAndCell,
        Self::HighTempAndStructural,
        Self::InsulatorAndCase,
    ];

    pub fn label_ko(self) -> &'static str {
        match self {
            Self::HeatSinkMetal => "방열 금속 · 히트파이프",
            Self::ThermalInterface => "열전달 패드 · 구리스 · 잠열재",
            Self::ElectronicsAndCell => "반도체 · 기판 · 배터리",
            Self::HighTempAndStructural => "고온 · 구조 금속",
            Self::InsulatorAndCase => "단열재 · 외장 케이스",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::HeatSinkMetal => "Heatsink Metals & Heat Pipes",
            Self::ThermalInterface => "TIM & Phase-Change Materials",
            Self::ElectronicsAndCell => "Semiconductors, PCB & Battery",
            Self::HighTempAndStructural => "Structural & High-Temp Alloys",
            Self::InsulatorAndCase => "Insulation & Enclosures",
        }
    }
}

impl SolidMaterialId {
    pub const PRESETS: [SolidMaterialId; 22] = [
        SolidMaterialId::Aluminum6063,
        SolidMaterialId::Aluminum6061,
        SolidMaterialId::CopperC10200,
        SolidMaterialId::CopperHeatPipe,
        SolidMaterialId::VaporChamberCu,
        SolidMaterialId::GraphiteSpreader,
        SolidMaterialId::ParaffinPcm55,
        SolidMaterialId::SiliconDie,
        SolidMaterialId::SiliconCarbide,
        SolidMaterialId::ThermalPasteTim,
        SolidMaterialId::PcbMultiLayerCu,
        SolidMaterialId::Fr4Pcb,
        SolidMaterialId::LithiumIonCell,
        SolidMaterialId::Stainless304,
        SolidMaterialId::CarbonSteel1020,
        SolidMaterialId::TitaniumTi64,
        SolidMaterialId::Inconel718,
        SolidMaterialId::YszTbc,
        SolidMaterialId::AluminaCeramic,
        SolidMaterialId::BorosilicateGlass,
        SolidMaterialId::MineralInsulation,
        SolidMaterialId::AbsPlastic,
    ];

    pub fn category(self) -> MaterialCategory {
        match self {
            Self::Aluminum6063
            | Self::Aluminum6061
            | Self::CopperC10200
            | Self::CopperHeatPipe
            | Self::VaporChamberCu
            | Self::GraphiteSpreader => MaterialCategory::HeatSinkMetal,
            Self::ThermalPasteTim | Self::ParaffinPcm55 => MaterialCategory::ThermalInterface,
            Self::SiliconDie
            | Self::SiliconCarbide
            | Self::PcbMultiLayerCu
            | Self::Fr4Pcb
            | Self::LithiumIonCell => MaterialCategory::ElectronicsAndCell,
            Self::Stainless304
            | Self::CarbonSteel1020
            | Self::TitaniumTi64
            | Self::Inconel718
            | Self::YszTbc
            | Self::AluminaCeramic => MaterialCategory::HighTempAndStructural,
            Self::BorosilicateGlass | Self::MineralInsulation | Self::AbsPlastic | Self::Custom => {
                MaterialCategory::InsulatorAndCase
            }
        }
    }

    pub fn display_name(self, is_ko: bool) -> String {
        if self == Self::Custom {
            return if is_ko {
                "사용자 정의 재질".into()
            } else {
                "Custom Material".into()
            };
        }
        let mat = SolidMaterial::preset(self);
        if is_ko {
            mat.name_ko
        } else {
            mat.name_en
        }
    }

    pub fn conductivity_stars(self) -> &'static str {
        let k = SolidMaterial::preset(self).k_300_w_m_k;
        if k >= 300.0 {
            "★★★★★"
        } else if k >= 100.0 {
            "★★★★☆"
        } else if k >= 20.0 {
            "★★★☆☆"
        } else if k >= 2.0 {
            "★★☆☆☆"
        } else {
            "★☆☆☆☆"
        }
    }

    /// Relative material cost multiplier per unit mass for quick A/B/C trade-off comparisons.
    pub fn relative_cost_tier(self) -> f64 {
        match self {
            Self::MineralInsulation => 0.5,
            Self::AbsPlastic => 0.6,
            Self::CarbonSteel1020 => 0.8,
            Self::Aluminum6063 | Self::Aluminum6061 => 1.0,
            Self::BorosilicateGlass => 1.2,
            Self::Stainless304 => 1.6,
            Self::Fr4Pcb => 2.0,
            Self::ThermalPasteTim => 2.8,
            Self::PcbMultiLayerCu => 2.6,
            Self::AluminaCeramic => 2.5,
            Self::ParaffinPcm55 => 2.4,
            Self::CopperC10200 => 3.2,
            Self::SiliconDie => 4.0,
            Self::SiliconCarbide => 4.8,
            Self::LithiumIonCell => 3.5,
            Self::GraphiteSpreader => 4.2,
            Self::CopperHeatPipe | Self::VaporChamberCu => 5.0,
            Self::Inconel718 | Self::TitaniumTi64 | Self::YszTbc => 8.5,
            Self::Custom => 2.0,
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        let n = s.trim().to_ascii_lowercase().replace(['-', '_', ' '], "");
        match n.as_str() {
            "copper" | "cu" | "copperc10200" | "구리" | "동" => Some(Self::CopperC10200),
            "aluminum6061" | "al6061" | "6061" => Some(Self::Aluminum6061),
            "aluminum" | "al" | "aluminum6063" | "al6063" | "알루미늄" => {
                Some(Self::Aluminum6063)
            }
            "heatpipe" | "copperheatpipe" | "히트파이프" => Some(Self::CopperHeatPipe),
            "vaporchamber" | "vaporchambercu" | "vc" | "베이퍼챔버" => {
                Some(Self::VaporChamberCu)
            }
            "graphite" | "graphitespreader" | "pgs" | "흑연" => Some(Self::GraphiteSpreader),
            "pcm" | "paraffin" | "paraffinpcm55" | "상변화" | "잠열재" => {
                Some(Self::ParaffinPcm55)
            }
            "stainless" | "ss304" | "stainless304" | "스테인리스" => Some(Self::Stainless304),
            "steel" | "carbonsteel" | "carbonsteel1020" | "강철" | "탄소강" => {
                Some(Self::CarbonSteel1020)
            }
            "titanium" | "ti64" | "ti6al4v" | "티타늄" => Some(Self::TitaniumTi64),
            "inconel" | "inconel718" | "in718" | "superalloy" | "인코넬" | "초내열합금" => {
                Some(Self::Inconel718)
            }
            "tbc" | "ysz" | "ysztbc" | "zirconia" | "열차폐코팅" | "지르코니아" => {
                Some(Self::YszTbc)
            }
            "silicon" | "si" | "silicondie" | "실리콘" | "반도체칩" => {
                Some(Self::SiliconDie)
            }
            "sic" | "siliconcarbide" | "탄화규소" => Some(Self::SiliconCarbide),
            "fr4" | "fr4pcb" => Some(Self::Fr4Pcb),
            "pcb" | "pcbmultilayercu" | "multilayerpcb" | "기판" => Some(Self::PcbMultiLayerCu),
            "battery" | "liion" | "lithiumioncell" | "jellyroll" | "배터리셀" => {
                Some(Self::LithiumIonCell)
            }
            "alumina" | "ceramic" | "al2o3" | "세라믹" | "알루미나" => {
                Some(Self::AluminaCeramic)
            }
            "tim" | "thermalpaste" | "써멀구리스" => Some(Self::ThermalPasteTim),
            "glass" | "borosilicate" | "유리" => Some(Self::BorosilicateGlass),
            "insulation" | "mineralwool" | "단열재" => Some(Self::MineralInsulation),
            "abs" | "absplastic" | "plastic" | "polycarbonate" | "플라스틱" | "케이스" => {
                Some(Self::AbsPlastic)
            }
            "custom" | "사용자정의" => Some(Self::Custom),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SolidMaterial {
    pub id: SolidMaterialId,
    pub name_ko: String,
    pub name_en: String,
    /// In-plane (`X, Y`) thermal conductivity at 300 K [W/(m·K)].
    pub k_300_w_m_k: f64,
    /// Temperature coefficient `dk/dT` [W/(m·K^2)] for `k(T) = k_300 + dk_dt*(T - 300)`.
    pub dk_dt: f64,
    /// Orthotropic through-plane (`Z`) conductivity ratio `k_z / k_xy`.
    #[serde(default = "default_anisotropy")]
    pub anisotropy_z_ratio: f64,
    /// Density [kg/m^3].
    pub rho_kg_m3: f64,
    /// Sensible specific heat at 300 K [J/(kg·K)].
    pub cp_j_kg_k: f64,
    /// Surface IR emissivity `0.0..=1.0`.
    pub emissivity: f64,
    /// Coefficient of thermal expansion [1/K].
    pub cte_1_k: f64,
    /// Young's modulus [GPa].
    pub youngs_gpa: f64,
    /// Poisson's ratio.
    pub poisson: f64,
    /// Yield / allowable stress [MPa].
    pub yield_mpa: f64,
    /// Recommended max continuous service temperature [K] (or capillary dryout limit for heat pipes).
    pub max_service_t_k: f64,
    /// Latent heat of fusion `L` [J/kg] for Phase-Change Materials (`0.0` for non-PCM solids).
    #[serde(default)]
    pub latent_heat_j_kg: f64,
    /// Melting temperature `T_m` [K] for PCM (`0.0` if non-PCM).
    #[serde(default)]
    pub melt_temp_k: f64,
    /// Half-width mushy-zone temperature band `Delta T_m` [K] for smooth enthalpy method.
    #[serde(default = "default_melt_band")]
    pub melt_band_k: f64,
}

impl SolidMaterial {
    pub fn preset(id: SolidMaterialId) -> Self {
        let mut base = match id {
            SolidMaterialId::CopperC10200 => Self::new_solid(
                id,
                "무산소 구리 (Copper C10200)",
                "OFHC Copper (C10200)",
                398.0,
                -0.068,
                1.0,
                8960.0,
                385.0,
                0.78,
                16.5e-6,
                117.0,
                0.34,
                210.0,
                523.15,
            ),
            SolidMaterialId::Aluminum6061 => Self::new_solid(
                id,
                "알루미늄 6061-T6",
                "Aluminum 6061-T6",
                167.0,
                0.045,
                1.0,
                2700.0,
                896.0,
                0.82,
                23.6e-6,
                68.9,
                0.33,
                276.0,
                473.15,
            ),
            SolidMaterialId::Aluminum6063 => Self::new_solid(
                id,
                "알루미늄 6063-T5 (방열판용)",
                "Aluminum 6063-T5 (Heatsink)",
                201.0,
                0.030,
                1.0,
                2700.0,
                900.0,
                0.85,
                23.4e-6,
                68.3,
                0.33,
                145.0,
                463.15,
            ),
            SolidMaterialId::CopperHeatPipe => Self::new_solid(
                id,
                "구리-물 소결 히트파이프 (등가 k=12,000)",
                "Sintered Cu-Water Heat Pipe (k_eff=12,000)",
                12_000.0,
                0.0,
                0.20, // axial super-conduction, radial k_z = 2400 W/(m·K)
                2450.0,
                520.0,
                0.78,
                16.5e-6,
                65.0,
                0.33,
                140.0,
                383.15, // 110 °C capillary dryout ceiling
            ),
            SolidMaterialId::VaporChamberCu => Self::new_solid(
                id,
                "초박형 구리 베이퍼챔버 (k_xy=18,000 / k_z=600)",
                "Copper Vapor Chamber (k_xy=18,000 / k_z=600)",
                18_000.0,
                0.0,
                0.0333, // ultra-high 2D planar spreading, moderate Z wick conduction
                2600.0,
                540.0,
                0.80,
                16.5e-6,
                58.0,
                0.33,
                130.0,
                378.15, // 105 °C wick dryout ceiling
            ),
            SolidMaterialId::GraphiteSpreader => Self::new_solid(
                id,
                "열분해 흑연 방열시트 (이방성 PGS)",
                "Pyrolytic Graphite Sheet (Orthotropic)",
                450.0,
                -0.35,
                0.02, // k_xy=450, k_z=9 W/(m·K)
                2100.0,
                710.0,
                0.86,
                1.2e-6,
                12.0,
                0.20,
                45.0,
                673.15,
            ),
            SolidMaterialId::ParaffinPcm55 => {
                let mut m = Self::new_solid(
                    id,
                    "상변화 잠열재 PCM (파라핀 복합재 T_m=55°C, L=210kJ/kg)",
                    "Paraffin-Graphite Composite PCM (T_m=55°C, L=210kJ/kg)",
                    3.2, // expanded-graphite enhanced PCM conductivity
                    -0.002,
                    1.0,
                    920.0,
                    2100.0,
                    0.88,
                    90.0e-6,
                    0.4,
                    0.40,
                    12.0,
                    383.15, // 110 °C max
                );
                m.latent_heat_j_kg = 210_000.0;
                m.melt_temp_k = 328.15; // 55 °C
                m.melt_band_k = 3.5;
                m
            }
            SolidMaterialId::Stainless304 => Self::new_solid(
                id,
                "스테인리스강 SUS304",
                "Stainless Steel 304",
                16.2,
                0.014,
                1.0,
                8000.0,
                500.0,
                0.45,
                17.2e-6,
                193.0,
                0.29,
                215.0,
                1143.15,
            ),
            SolidMaterialId::CarbonSteel1020 => Self::new_solid(
                id,
                "탄소강 (AISI 1020)",
                "Carbon Steel (AISI 1020)",
                51.9,
                -0.032,
                1.0,
                7870.0,
                486.0,
                0.79,
                11.7e-6,
                205.0,
                0.29,
                350.0,
                813.15,
            ),
            SolidMaterialId::TitaniumTi64 => Self::new_solid(
                id,
                "티타늄 합금 (Ti-6Al-4V)",
                "Titanium Ti-6Al-4V",
                6.7,
                0.013,
                1.0,
                4430.0,
                526.0,
                0.55,
                8.6e-6,
                113.8,
                0.34,
                880.0,
                673.15,
            ),
            SolidMaterialId::SiliconDie => Self::new_solid(
                id,
                "단결정 실리콘 (반도체 칩 Die)",
                "Monocrystalline Silicon (IC Die)",
                148.0,
                -0.42,
                1.0,
                2329.0,
                705.0,
                0.65,
                2.6e-6,
                165.0,
                0.22,
                180.0,
                378.15, // 105 °C TJmax typical
            ),
            SolidMaterialId::SiliconCarbide => Self::new_solid(
                id,
                "탄화규소 SiC (파워 반도체 모듈)",
                "Silicon Carbide (SiC Power Die)",
                370.0,
                -0.85,
                1.0,
                3210.0,
                690.0,
                0.85,
                4.0e-6,
                410.0,
                0.14,
                450.0,
                448.15, // 175 °C TJmax
            ),
            SolidMaterialId::Fr4Pcb => Self::new_solid(
                id,
                "FR-4 단층 에폭시 기판",
                "FR-4 Epoxy Glass PCB (Bare)",
                0.85,
                0.0005,
                0.40,
                1850.0,
                1150.0,
                0.90,
                14.0e-6,
                24.0,
                0.15,
                280.0,
                403.15,
            ),
            SolidMaterialId::PcbMultiLayerCu => Self::new_solid(
                id,
                "4층 동박 PCB (이방성 k_xy=22 / k_z=0.45)",
                "4-Layer Cu/FR-4 PCB (Orthotropic)",
                22.0,
                -0.004,
                0.0205,
                2250.0,
                980.0,
                0.88,
                15.0e-6,
                28.0,
                0.18,
                260.0,
                403.15,
            ),
            SolidMaterialId::LithiumIonCell => Self::new_solid(
                id,
                "리튬이온 21700 셀 (이방성 k_r=1.5 / k_z=28)",
                "Li-Ion 21700 Jellyroll (Orthotropic)",
                1.5,
                0.0,
                18.67,
                2680.0,
                1020.0,
                0.80,
                18.0e-6,
                18.0,
                0.30,
                95.0,
                333.15, // 60 °C EV safety threshold
            ),
            SolidMaterialId::AluminaCeramic => Self::new_solid(
                id,
                "알루미나 세라믹 (Al₂O₃ 96%)",
                "Alumina Ceramic (Al₂O₃ 96%)",
                28.0,
                -0.045,
                1.0,
                3800.0,
                775.0,
                0.88,
                7.4e-6,
                330.0,
                0.22,
                300.0,
                1673.15,
            ),
            SolidMaterialId::ThermalPasteTim => Self::new_solid(
                id,
                "고성능 써멀 인터페이스(TIM)",
                "High-Performance Thermal Paste (TIM)",
                8.5,
                -0.002,
                1.0,
                2600.0,
                850.0,
                0.92,
                45.0e-6,
                0.05,
                0.45,
                5.0,
                423.15,
            ),
            SolidMaterialId::BorosilicateGlass => Self::new_solid(
                id,
                "붕규산 내열유리 (Pyrex)",
                "Borosilicate Glass",
                1.14,
                0.0012,
                1.0,
                2230.0,
                830.0,
                0.92,
                3.3e-6,
                64.0,
                0.20,
                65.0,
                763.15,
            ),
            SolidMaterialId::MineralInsulation => Self::new_solid(
                id,
                "고밀도 미네랄울 단열재",
                "Mineral Wool Thermal Insulation",
                0.040,
                0.00015,
                1.0,
                120.0,
                840.0,
                0.90,
                6.0e-6,
                0.02,
                0.15,
                1.0,
                973.15,
            ),
            SolidMaterialId::AbsPlastic => Self::new_solid(
                id,
                "ABS 플라스틱 외장 케이스",
                "ABS Plastic Enclosure",
                0.22,
                0.0,
                1.0,
                1050.0,
                1400.0,
                0.92,
                85.0e-6,
                2.3,
                0.38,
                42.0,
                363.15, // 90 °C continuous limit
            ),
            SolidMaterialId::Inconel718 => Self::new_solid(
                id,
                "인코넬 718 니켈기 초내열합금",
                "Inconel 718 Nickel Superalloy",
                11.4,
                0.0155,
                1.0,
                8190.0,
                435.0,
                0.72,
                13.0e-6,
                200.0,
                0.29,
                1035.0,
                1253.15, // 980 °C blade metal service limit
            ),
            SolidMaterialId::YszTbc => Self::new_solid(
                id,
                "지르코니아 열차폐 코팅 (YSZ TBC)",
                "YSZ Ceramic Thermal Barrier Coating (TBC)",
                1.6,
                -0.0002,
                0.85,
                5600.0,
                500.0,
                0.55,
                10.5e-6,
                40.0,
                0.22,
                220.0,
                1673.15, // 1400 °C ceramic TBC surface limit
            ),
            SolidMaterialId::Custom => Self::new_solid(
                id,
                "사용자 정의 재질",
                "Custom Material",
                120.0,
                0.0,
                1.0,
                2700.0,
                900.0,
                0.85,
                20.0e-6,
                70.0,
                0.33,
                200.0,
                500.0,
            ),
        };
        if base.melt_band_k <= 0.1 {
            base.melt_band_k = 4.0;
        }
        base
    }

    #[allow(clippy::too_many_arguments)]
    fn new_solid(
        id: SolidMaterialId,
        name_ko: &str,
        name_en: &str,
        k_300_w_m_k: f64,
        dk_dt: f64,
        anisotropy_z_ratio: f64,
        rho_kg_m3: f64,
        cp_j_kg_k: f64,
        emissivity: f64,
        cte_1_k: f64,
        youngs_gpa: f64,
        poisson: f64,
        yield_mpa: f64,
        max_service_t_k: f64,
    ) -> Self {
        Self {
            id,
            name_ko: name_ko.into(),
            name_en: name_en.into(),
            k_300_w_m_k,
            dk_dt,
            anisotropy_z_ratio,
            rho_kg_m3,
            cp_j_kg_k,
            emissivity,
            cte_1_k,
            youngs_gpa,
            poisson,
            yield_mpa,
            max_service_t_k,
            latent_heat_j_kg: 0.0,
            melt_temp_k: 0.0,
            melt_band_k: 4.0,
        }
    }

    /// Evaluates in-plane (`X, Y`) temperature-dependent thermal conductivity `k_xy(T)` [W/(m·K)].
    #[inline]
    pub fn conductivity_at(&self, t_k: f64) -> f64 {
        let k = self.k_300_w_m_k + self.dk_dt * (t_k - 300.0);
        k.clamp(self.k_300_w_m_k * 0.20, self.k_300_w_m_k * 3.0)
            .max(0.005)
    }

    /// Evaluates through-plane (`Z`) orthotropic thermal conductivity `k_z(T)` [W/(m·K)].
    #[inline]
    pub fn conductivity_z_at(&self, t_k: f64) -> f64 {
        let ratio = self.anisotropy_z_ratio.clamp(0.002, 100.0);
        (self.conductivity_at(t_k) * ratio).max(0.005)
    }

    /// Returns true if this material models latent heat of fusion (PCM).
    #[inline]
    pub fn is_phase_change(&self) -> bool {
        self.latent_heat_j_kg > 1.0 && self.melt_temp_k > 100.0
    }

    /// Returns true if this material is a two-phase capillary device (Heat Pipe or Vapor Chamber).
    #[inline]
    pub fn is_two_phase_vapor_device(&self) -> bool {
        matches!(
            self.id,
            SolidMaterialId::CopperHeatPipe | SolidMaterialId::VaporChamberCu
        )
    }

    /// Evaluates effective specific heat `cp_eff(T)` [J/(kg·K)] via the smooth Gaussian
    /// Effective Heat Capacity / Enthalpy method for Phase-Change Materials (PCM).
    #[inline]
    pub fn effective_cp_at(&self, t_k: f64) -> f64 {
        if !self.is_phase_change() {
            return self.cp_j_kg_k;
        }
        let dt_m = self.melt_band_k.max(0.5);
        let z = (t_k - self.melt_temp_k) / dt_m;
        let gauss = (-z * z).exp() / (dt_m * std::f64::consts::PI.sqrt());
        self.cp_j_kg_k + self.latent_heat_j_kg * gauss
    }

    /// Smooth liquid melt fraction `f_L(T)` in `0.0..=1.0` (`0` = solid, `1` = fully melted):
    /// the integral of the latent peak in [`Self::effective_cp_at`].
    #[inline]
    pub fn melt_fraction_at(&self, t_k: f64) -> f64 {
        if !self.is_phase_change() {
            return 0.0;
        }
        0.5 * (1.0 + erf((t_k - self.melt_temp_k) / self.melt_band_k.max(0.5)))
    }

    /// Specific enthalpy `H(T) = cp T + L f_L(T)` [J/kg]; `dH/dT` is [`Self::effective_cp_at`].
    #[inline]
    pub fn enthalpy_at(&self, t_k: f64) -> f64 {
        self.cp_j_kg_k * t_k + self.latent_heat_j_kg.max(0.0) * self.melt_fraction_at(t_k)
    }

    /// Inverse of [`Self::enthalpy_at`].
    pub fn temperature_from_enthalpy(&self, h_j_kg: f64) -> f64 {
        let cp = self.cp_j_kg_k.max(1e-6);
        if !self.is_phase_change() {
            return h_j_kg / cp;
        }
        // Sensible heat alone bounds the root from above, the full latent heat from below.
        let (mut lo, mut hi) = ((h_j_kg - self.latent_heat_j_kg) / cp, h_j_kg / cp);
        let mut t = self.melt_temp_k.clamp(lo, hi);
        for _ in 0..100 {
            let f = self.enthalpy_at(t) - h_j_kg;
            if f > 0.0 {
                hi = t;
            } else {
                lo = t;
            }
            let newton = t - f / self.effective_cp_at(t);
            let next = if newton > lo && newton < hi {
                newton
            } else {
                0.5 * (lo + hi)
            };
            if (next - t).abs() < 1e-10 * t.abs().max(1.0) {
                return next;
            }
            t = next;
        }
        t
    }

    /// Thermal diffusivity `\alpha = k / (\rho * cp)` [m^2/s].
    #[inline]
    pub fn diffusivity_at(&self, t_k: f64) -> f64 {
        self.conductivity_at(t_k) / (self.rho_kg_m3 * self.effective_cp_at(t_k)).max(1.0)
    }
}

/// Error function, fractional error below 1.2e-7 (Press et al., *Numerical Recipes*, `erfcc`).
pub(crate) fn erf(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = [
        0.170_872_77,
        -0.822_152_23,
        1.488_515_87,
        -1.135_203_98,
        0.278_868_07,
        -0.186_288_06,
        0.096_784_18,
        0.374_091_96,
        1.000_023_68,
        -1.265_512_23,
    ]
    .iter()
    .fold(0.0, |acc, c| acc * t + c);
    let erfc = t * (-z * z + poly).exp();
    if x >= 0.0 {
        1.0 - erfc
    } else {
        erfc - 1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enthalpy_is_the_integral_of_effective_cp_and_inverts() {
        let pcm = SolidMaterial::preset(SolidMaterialId::ParaffinPcm55);
        let (t0, t1, n) = (280.0, 380.0, 20_000);
        let dt = (t1 - t0) / n as f64;
        let integral: f64 = (0..n)
            .map(|i| pcm.effective_cp_at(t0 + (i as f64 + 0.5) * dt) * dt)
            .sum();
        let dh = pcm.enthalpy_at(t1) - pcm.enthalpy_at(t0);
        assert!((integral / dh - 1.0).abs() < 1e-5, "{integral} vs {dh}");
        // The full latent heat is absorbed across the band.
        let latent = dh - pcm.cp_j_kg_k * (t1 - t0);
        assert!((latent / pcm.latent_heat_j_kg - 1.0).abs() < 1e-5);
        for t in [250.0, 320.0, 327.9, 328.15, 329.0, 360.0] {
            let back = pcm.temperature_from_enthalpy(pcm.enthalpy_at(t));
            assert!((back - t).abs() < 1e-6, "{t} -> {back}");
        }
    }

    #[test]
    fn erf_matches_tabulated_values() {
        // Abramowitz & Stegun, table 7.1.
        for (x, v) in [
            (0.0, 0.0),
            (0.5, 0.520_499_88),
            (1.0, 0.842_700_79),
            (2.0, 0.995_322_27),
        ] {
            assert!((erf(x) - v).abs() < 2e-7, "erf({x})={}", erf(x));
            assert!((erf(-x) + v).abs() < 2e-7);
        }
    }
}
