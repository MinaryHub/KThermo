//! Engineering solid thermal & thermo-elastic material database with temperature-dependent `k(T)` and `cp(T)`.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SolidMaterialId {
    CopperC10200,
    Aluminum6061,
    Aluminum6063,
    Stainless304,
    CarbonSteel1020,
    TitaniumTi64,
    SiliconDie,
    Fr4Pcb,
    AluminaCeramic,
    ThermalPasteTim,
    BorosilicateGlass,
    MineralInsulation,
    Custom,
}

impl SolidMaterialId {
    pub const PRESETS: [SolidMaterialId; 12] = [
        SolidMaterialId::Aluminum6063,
        SolidMaterialId::Aluminum6061,
        SolidMaterialId::CopperC10200,
        SolidMaterialId::SiliconDie,
        SolidMaterialId::ThermalPasteTim,
        SolidMaterialId::Fr4Pcb,
        SolidMaterialId::Stainless304,
        SolidMaterialId::CarbonSteel1020,
        SolidMaterialId::TitaniumTi64,
        SolidMaterialId::AluminaCeramic,
        SolidMaterialId::BorosilicateGlass,
        SolidMaterialId::MineralInsulation,
    ];

    pub fn from_name(s: &str) -> Option<Self> {
        let n = s.trim().to_ascii_lowercase().replace(['-', '_', ' '], "");
        match n.as_str() {
            "copper" | "cu" | "copperc10200" | "구리" | "동" => Some(Self::CopperC10200),
            "aluminum6061" | "al6061" | "6061" => Some(Self::Aluminum6061),
            "aluminum" | "al" | "aluminum6063" | "al6063" | "알루미늄" => {
                Some(Self::Aluminum6063)
            }
            "stainless" | "ss304" | "stainless304" | "스테인리스" => Some(Self::Stainless304),
            "steel" | "carbonsteel" | "carbonsteel1020" | "강철" | "탄소강" => {
                Some(Self::CarbonSteel1020)
            }
            "titanium" | "ti64" | "ti6al4v" | "티타늄" => Some(Self::TitaniumTi64),
            "silicon" | "si" | "silicondie" | "실리콘" | "반도체칩" => {
                Some(Self::SiliconDie)
            }
            "fr4" | "pcb" | "fr4pcb" | "기판" => Some(Self::Fr4Pcb),
            "alumina" | "ceramic" | "al2o3" | "세라믹" | "알루미나" => {
                Some(Self::AluminaCeramic)
            }
            "tim" | "thermalpaste" | "써멀구리스" => Some(Self::ThermalPasteTim),
            "glass" | "borosilicate" | "유리" => Some(Self::BorosilicateGlass),
            "insulation" | "mineralwool" | "단열재" => Some(Self::MineralInsulation),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SolidMaterial {
    pub id: SolidMaterialId,
    pub name_ko: String,
    pub name_en: String,
    /// Thermal conductivity at 300 K [W/(m·K)].
    pub k_300_w_m_k: f64,
    /// Temperature coefficient `dk/dT` [W/(m·K^2)] for `k(T) = k_300 + dk_dt*(T - 300)`.
    pub dk_dt: f64,
    /// Density [kg/m^3].
    pub rho_kg_m3: f64,
    /// Specific heat at 300 K [J/(kg·K)].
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
    /// Recommended max continuous service temperature [K].
    pub max_service_t_k: f64,
}

impl SolidMaterial {
    pub fn preset(id: SolidMaterialId) -> Self {
        match id {
            SolidMaterialId::CopperC10200 => Self {
                id,
                name_ko: "무산소 구리 (Copper C10200)".into(),
                name_en: "OFHC Copper (C10200)".into(),
                k_300_w_m_k: 398.0,
                dk_dt: -0.068,
                rho_kg_m3: 8960.0,
                cp_j_kg_k: 385.0,
                emissivity: 0.78, // oxidized/coated heatsink finish
                cte_1_k: 16.5e-6,
                youngs_gpa: 117.0,
                poisson: 0.34,
                yield_mpa: 210.0,
                max_service_t_k: 523.15,
            },
            SolidMaterialId::Aluminum6061 => Self {
                id,
                name_ko: "알루미늄 6061-T6".into(),
                name_en: "Aluminum 6061-T6".into(),
                k_300_w_m_k: 167.0,
                dk_dt: 0.045,
                rho_kg_m3: 2700.0,
                cp_j_kg_k: 896.0,
                emissivity: 0.82, // anodized aluminum
                cte_1_k: 23.6e-6,
                youngs_gpa: 68.9,
                poisson: 0.33,
                yield_mpa: 276.0,
                max_service_t_k: 473.15,
            },
            SolidMaterialId::Aluminum6063 => Self {
                id,
                name_ko: "알루미늄 6063-T5 (방열판용)".into(),
                name_en: "Aluminum 6063-T5 (Heatsink)".into(),
                k_300_w_m_k: 201.0,
                dk_dt: 0.030,
                rho_kg_m3: 2700.0,
                cp_j_kg_k: 900.0,
                emissivity: 0.85, // black anodized extrusion
                cte_1_k: 23.4e-6,
                youngs_gpa: 68.3,
                poisson: 0.33,
                yield_mpa: 145.0,
                max_service_t_k: 463.15,
            },
            SolidMaterialId::Stainless304 => Self {
                id,
                name_ko: "스테인리스강 SUS304".into(),
                name_en: "Stainless Steel 304".into(),
                k_300_w_m_k: 16.2,
                dk_dt: 0.014,
                rho_kg_m3: 8000.0,
                cp_j_kg_k: 500.0,
                emissivity: 0.45,
                cte_1_k: 17.2e-6,
                youngs_gpa: 193.0,
                poisson: 0.29,
                yield_mpa: 215.0,
                max_service_t_k: 1143.15,
            },
            SolidMaterialId::CarbonSteel1020 => Self {
                id,
                name_ko: "탄소강 (AISI 1020)".into(),
                name_en: "Carbon Steel (AISI 1020)".into(),
                k_300_w_m_k: 51.9,
                dk_dt: -0.032,
                rho_kg_m3: 7870.0,
                cp_j_kg_k: 486.0,
                emissivity: 0.79,
                cte_1_k: 11.7e-6,
                youngs_gpa: 205.0,
                poisson: 0.29,
                yield_mpa: 350.0,
                max_service_t_k: 813.15,
            },
            SolidMaterialId::TitaniumTi64 => Self {
                id,
                name_ko: "티타늄 합금 (Ti-6Al-4V)".into(),
                name_en: "Titanium Ti-6Al-4V".into(),
                k_300_w_m_k: 6.7,
                dk_dt: 0.013,
                rho_kg_m3: 4430.0,
                cp_j_kg_k: 526.0,
                emissivity: 0.55,
                cte_1_k: 8.6e-6,
                youngs_gpa: 113.8,
                poisson: 0.34,
                yield_mpa: 880.0,
                max_service_t_k: 673.15,
            },
            SolidMaterialId::SiliconDie => Self {
                id,
                name_ko: "단결정 실리콘 (반도체 칩 Die)".into(),
                name_en: "Monocrystalline Silicon (IC Die)".into(),
                k_300_w_m_k: 148.0,
                dk_dt: -0.42,
                rho_kg_m3: 2329.0,
                cp_j_kg_k: 705.0,
                emissivity: 0.65,
                cte_1_k: 2.6e-6,
                youngs_gpa: 165.0,
                poisson: 0.22,
                yield_mpa: 180.0,
                max_service_t_k: 378.15, // 105 °C TJmax typical
            },
            SolidMaterialId::Fr4Pcb => Self {
                id,
                name_ko: "FR-4 인쇄회로기판 (PCB)".into(),
                name_en: "FR-4 Epoxy Glass PCB".into(),
                k_300_w_m_k: 0.85,
                dk_dt: 0.0005,
                rho_kg_m3: 1850.0,
                cp_j_kg_k: 1150.0,
                emissivity: 0.90,
                cte_1_k: 14.0e-6,
                youngs_gpa: 24.0,
                poisson: 0.15,
                yield_mpa: 280.0,
                max_service_t_k: 403.15, // Tg ~ 130 °C
            },
            SolidMaterialId::AluminaCeramic => Self {
                id,
                name_ko: "알루미나 세라믹 (Al₂O₃ 96%)".into(),
                name_en: "Alumina Ceramic (Al₂O₃ 96%)".into(),
                k_300_w_m_k: 28.0,
                dk_dt: -0.045,
                rho_kg_m3: 3800.0,
                cp_j_kg_k: 775.0,
                emissivity: 0.88,
                cte_1_k: 7.4e-6,
                youngs_gpa: 330.0,
                poisson: 0.22,
                yield_mpa: 300.0,
                max_service_t_k: 1673.15,
            },
            SolidMaterialId::ThermalPasteTim => Self {
                id,
                name_ko: "고성능 써멀 인터페이스(TIM)".into(),
                name_en: "High-Performance Thermal Paste (TIM)".into(),
                k_300_w_m_k: 8.5,
                dk_dt: -0.002,
                rho_kg_m3: 2600.0,
                cp_j_kg_k: 850.0,
                emissivity: 0.92,
                cte_1_k: 45.0e-6,
                youngs_gpa: 0.05,
                poisson: 0.45,
                yield_mpa: 5.0,
                max_service_t_k: 423.15,
            },
            SolidMaterialId::BorosilicateGlass => Self {
                id,
                name_ko: "붕규산 내열유리 (Pyrex)".into(),
                name_en: "Borosilicate Glass".into(),
                k_300_w_m_k: 1.14,
                dk_dt: 0.0012,
                rho_kg_m3: 2230.0,
                cp_j_kg_k: 830.0,
                emissivity: 0.92,
                cte_1_k: 3.3e-6,
                youngs_gpa: 64.0,
                poisson: 0.20,
                yield_mpa: 65.0,
                max_service_t_k: 763.15,
            },
            SolidMaterialId::MineralInsulation => Self {
                id,
                name_ko: "고밀도 미네랄울 단열재".into(),
                name_en: "Mineral Wool Thermal Insulation".into(),
                k_300_w_m_k: 0.040,
                dk_dt: 0.00015,
                rho_kg_m3: 120.0,
                cp_j_kg_k: 840.0,
                emissivity: 0.90,
                cte_1_k: 6.0e-6,
                youngs_gpa: 0.02,
                poisson: 0.15,
                yield_mpa: 1.0,
                max_service_t_k: 973.15,
            },
            SolidMaterialId::Custom => Self {
                id,
                name_ko: "사용자 정의 재질".into(),
                name_en: "Custom Material".into(),
                k_300_w_m_k: 120.0,
                dk_dt: 0.0,
                rho_kg_m3: 2700.0,
                cp_j_kg_k: 900.0,
                emissivity: 0.85,
                cte_1_k: 20.0e-6,
                youngs_gpa: 70.0,
                poisson: 0.33,
                yield_mpa: 200.0,
                max_service_t_k: 500.0,
            },
        }
    }

    /// Evaluates temperature-dependent thermal conductivity `k(T)` [W/(m·K)], clamped safely.
    #[inline]
    pub fn conductivity_at(&self, t_k: f64) -> f64 {
        let k = self.k_300_w_m_k + self.dk_dt * (t_k - 300.0);
        k.clamp(self.k_300_w_m_k * 0.20, self.k_300_w_m_k * 3.0)
            .max(0.005)
    }

    /// Thermal diffusivity `\alpha = k / (\rho * cp)` [m^2/s].
    #[inline]
    pub fn diffusivity_at(&self, t_k: f64) -> f64 {
        self.conductivity_at(t_k) / (self.rho_kg_m3 * self.cp_j_kg_k).max(1.0)
    }
}
