//! Guided Non-Expert UX Layer for KThermo (Preserving 100% of Expert Solver Physics):
//! - Interactive `[?]` Engineering Glossary (`HelpTopic`, `draw_help_button`, `draw_help_modal`)
//! - Categorized Material Picker (`draw_categorized_material_combo`) with conductivity stars & cost tier
//! - Plain-Language Traffic-Light Diagnosis Card (`draw_plain_language_diagnosis_card`)
//! - Side-by-Side Design Snapshot Comparison (`DesignSnapshot`, `compute_scene_mass_and_cost`, `draw_design_compare_card`)
//! - Purpose-Driven Home Launcher Modal (`draw_home_launcher_modal`)
//! - 3-Step CAD Import Thermal Wizard (`CadImportWizardState`, `draw_cad_import_wizard_modal`)
//! - Offline Ko/En Natural-Language Command Assistant (`execute_assistant_command`, `draw_assistant_bar`)

use egui::{Color32, RichText, ScrollArea, Stroke, Ui, Vec2};

use kthermo_core::materials::{MaterialCategory, SolidMaterial, SolidMaterialId};
use kthermo_core::mesh3d::{ThermalPreset3D, ThermalScene3D, TriMesh, VolumeShape};
use kthermo_core::report::{build_plain_language_diagnosis, PlainVerdictLevel};
use kthermo_core::solver3d::ThermalSolution3D;

use crate::i18n::{CoolingEnvironmentPreset, Lang, WorkspaceTab};
use crate::smart_controls::{PresetChip, SmartParam, UnitDomain};
use crate::ui::{AppState, SceneSnapshot};
use crate::ui_commercial::CommercialSubTab;

/// Interactive `[?]` plain-language glossary topics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HelpTopic {
    ThermalResistance,
    ConvectionH,
    ContactTim,
    PressureDrop,
    SafetyFactorFos,
    CpkYield,
    Exergy,
    PsychroHvac,
    HeatExchangerNtu,
    CadImport,
    SurfaceRadiation,
}

impl HelpTopic {
    pub fn title(self, lang: Lang) -> &'static str {
        match self {
            Self::ThermalResistance => lang.pick("열저항 (R_θ,ja)", "Thermal Resistance (R_θ,ja)"),
            Self::ConvectionH => lang.pick("대류 열전달 계수 (h)", "Convection Coefficient (h)"),
            Self::ContactTim => {
                lang.pick("접촉 열저항 · 서멀 패드 (TIM)", "Contact Resistance / TIM")
            }
            Self::PressureDrop => lang.pick("압력강하 (ΔP) · 송풍 동력", "Pressure Drop (ΔP)"),
            Self::SafetyFactorFos => lang.pick("안전계수 (FoS) · 열응력", "Safety Factor (FoS)"),
            Self::CpkYield => lang.pick("공정능력 (Cpk) · 양산 합격률", "Process Yield (Cpk)"),
            Self::Exergy => lang.pick("엑서지 (Exergy) · 가용에너지 손실", "Exergy Destruction"),
            Self::PsychroHvac => lang.pick(
                "습공기 · 냉방부하 (kW / 평형)",
                "Psychrometrics & Cooling Load",
            ),
            Self::HeatExchangerNtu => {
                lang.pick("열교환기 효율 (ε-NTU)", "Heat Exchanger Effectiveness")
            }
            Self::CadImport => {
                lang.pick("3D CAD 불러오기 · 단위 자동감지", "CAD Import & Unit Scale")
            }
            Self::SurfaceRadiation => lang.pick(
                "복사 방열 · 표면 마감 (ε)",
                "Surface Radiation & Emissivity",
            ),
        }
    }

    pub fn summary(self, lang: Lang) -> &'static str {
        match self {
            Self::ThermalResistance => lang.pick(
                "발열 1W당 온도가 몇 °C 오르는지를 뜻합니다. 숫자가 작을수록 열이 밖으로 잘 빠져나가는 좋은 방열 설계입니다.",
                "Degrees of temperature rise per Watt of heat. Lower R_θ means heat escapes more easily.",
            ),
            Self::ConvectionH => lang.pick(
                "공기나 물이 표면에서 열을 뺏어 가는 세기입니다. 무팬 실내는 약 8~12, 조용한 팬은 25~35, 일반 공랭팬은 50~70, 수냉 블록은 1,000 이상입니다.",
                "How strongly air or liquid carries heat away: ~8–12 still air, 25–35 quiet fan, 50–70 std fan, >1000 water block.",
            ),
            Self::ContactTim => lang.pick(
                "두 부품이 닿아도 미세한 공기층 때문에 열이 막힙니다. 서멀 구리스나 패드(TIM)를 쓰면 틈을 메워 온도를 크게 낮출 수 있습니다.",
                "Microscopic air gaps block heat between touching parts. Thermal paste or gap pads fill those voids.",
            ),
            Self::PressureDrop => lang.pick(
                "바람이나 냉각수가 방열 핀 사이를 지날 때 생기는 저항입니다. 너무 크면 팬 소음이 커지거나 유량이 줄어듭니다.",
                "Airflow or coolant resistance through fins. High ΔP demands louder fans or stronger pumps.",
            ),
            Self::SafetyFactorFos => lang.pick(
                "재료가 버티는 힘 ÷ 열팽창으로 생긴 응력입니다. 1.5 이상이면 일반 설계 기준 안전, 1.0 미만이면 변형·균열 위험이 있습니다.",
                "Material yield strength divided by thermal stress. ≥1.5 is recommended; <1.0 risks permanent warp or crack.",
            ),
            Self::CpkYield => lang.pick(
                "실제 양산품 1,000개마다 치수·재질 오차가 있어도 온도 기준을 통과할 확률을 수치화한 지표입니다. 보통 Cpk ≥ 1.33을 목표로 합니다.",
                "Measures how reliably mass-produced units meet temperature limits despite tolerances. Cpk ≥ 1.33 is typical.",
            ),
            Self::Exergy => lang.pick(
                "단순 열에너지가 아니라 실제로 일(전기·동력)로 바꿀 수 있는 '질 높은 에너지'가 어느 부품에서 많이 손실되는지 보여줍니다.",
                "Shows where useful work potential is lost in a power or refrigeration cycle.",
            ),
            Self::PsychroHvac => lang.pick(
                "실내 면적(평/m²)과 목표 온도에 맞춰 에어컨·공조기가 시간당 빼야 할 열량(냉방능력 kW)과 하루 제습량(L/일)을 계산합니다.",
                "Estimates required cooling capacity (kW) and dehumidification rate (L/day) from room size and target temperature.",
            ),
            Self::HeatExchangerNtu => lang.pick(
                "뜨거운 쪽과 차가운 쪽 유체가 만났을 때 이론상 최대 열전달의 몇 %를 실제로 교환하는지(ε) 평가합니다.",
                "Effectiveness (ε) reports what fraction of the maximum possible heat transfer your heat exchanger achieves.",
            ),
            Self::CadImport => lang.pick(
                "STEP/IGES/STL/OBJ/Kreate 파일을 열면 크기를 보고 mm·m·inch 단위를 자동 감지합니다. 초보자 모드에서는 발열 부품 지정 마법사가 자동으로 열립니다.",
                "Imports STEP/IGES/STL/OBJ/Kreate solids with auto unit scaling and launches a 3-step heat setup wizard.",
            ),
            Self::SurfaceRadiation => lang.pick(
                "팬이 없는 밀폐형·자연냉각 제품에서는 빛(적외선)으로 열이 나가는 복사 방열이 전체의 20~40%를 차지합니다. 흑색 아노다이징이나 도장이 유리합니다.",
                "In fanless designs, infrared radiation accounts for 20–40% of heat loss. Black anodizing or paint increases ε.",
            ),
        }
    }

    pub fn analogy(self, lang: Lang) -> &'static str {
        match self {
            Self::ThermalResistance => lang.pick(
                "비유: 좁은 문(큰 저항)보다 넓은 문(작은 저항)으로 사람이 훨씬 빨리 빠져나가는 것과 같습니다.",
                "Analogy: Like a wider doorway letting a crowd exit faster.",
            ),
            Self::ConvectionH => lang.pick(
                "비유: 뜨거운 국을 가만히 식히는 것(자연대류) vs 입으로 불어 식히는 것(강제대류)의 차이입니다.",
                "Analogy: Letting soup cool on a table vs blowing on it.",
            ),
            Self::ContactTim => lang.pick(
                "비유: 거친 나무 두 장 사이에 투명 본드를 채워 틈을 없애는 것과 비슷합니다.",
                "Analogy: Smoothing two rough surfaces with a gap filler so heat walks straight across.",
            ),
            Self::PressureDrop => lang.pick(
                "비유: 굵은 빨대와 가는 빨대로 물을 마실 때 필요한 힘의 차이입니다.",
                "Analogy: Drinking through a wide straw vs a narrow straw.",
            ),
            Self::SafetyFactorFos => lang.pick(
                "비유: 100kg을 버티는 밧줄에 50kg을 매달면 안전계수는 2.0입니다.",
                "Analogy: Hanging 50 kg on a 100 kg rated rope gives FoS = 2.0.",
            ),
            Self::CpkYield => lang.pick(
                "비유: 같은 레시피로 빵을 1,000개 구워도 모두 규격 안에 들어올 안정성 점수입니다.",
                "Analogy: How consistently 1,000 baked loaves stay inside the quality box.",
            ),
            Self::Exergy => lang.pick(
                "비유: 같은 100 kcal라도 뜨거운 커피(고품질)와 미지근한 욕조물(저품질)은 쓸 수 있는 가치가 다릅니다.",
                "Analogy: Hot steam carries far more usable work potential than lukewarm water.",
            ),
            Self::PsychroHvac => lang.pick(
                "비유: 10평(약 33m²) 거실의 표준 여름철 냉방 기준은 약 3.5~4.5kW(가정용 10~13평형)입니다.",
                "Analogy: A ~33 m² living room typically needs 3.5–4.5 kW of cooling in summer.",
            ),
            Self::HeatExchangerNtu => lang.pick(
                "비유: 두 사람이 반대 방향으로 스쳐 지나가면(대향류) 같은 방향으로 걸을 때보다 대화를 더 오래 나눌 수 있습니다.",
                "Analogy: Counter-flow gives hot and cold streams more opportunity to exchange energy.",
            ),
            Self::CadImport => lang.pick(
                "비유: 3D 설계 파일을 가져오면 '어떤 덩어리가 뜨겁고, 바람이 얼마나 부는가' 3가지만 입력하면 끝납니다.",
                "Analogy: Bring a 3D solid, answer 3 quick questions, and get a thermal heatmap.",
            ),
            Self::SurfaceRadiation => lang.pick(
                "비유: 여름철 모닥불 앞에서 바람이 없어도 얼굴이 따뜻한 이유와 같은 원리입니다.",
                "Analogy: Feeling warmth from a campfire even with zero wind.",
            ),
        }
    }

    pub fn rule_of_thumb(self, lang: Lang) -> &'static str {
        match self {
            Self::ThermalResistance => lang.pick(
                "목표: 65W CPU 방열판 기준 0.3~0.8 K/W 이하 권장",
                "Target: 0.3–0.8 K/W for a 65 W CPU heatsink",
            ),
            Self::ConvectionH => lang.pick(
                "빠른 기준: 무팬 8.5 · 저소음 28 · 일반팬 52 · 수냉 1850 W/m²K",
                "Quick ref: Still 8.5 · Quiet 28 · Std 52 · Liquid 1850 W/m²K",
            ),
            Self::ContactTim => lang.pick(
                "빠른 기준: 납땜 3 · 구리스 25 · 실리콘 패드 120 · 건조 체결 250 mm²K/W",
                "Quick ref: Solder 3 · Paste 25 · Pad 120 · Dry 250 mm²K/W",
            ),
            Self::PressureDrop => lang.pick(
                "권장: 소형 PC 팬 < 35 Pa, 서버 팬 < 150 Pa",
                "Guide: PC fans < 35 Pa, server blowers < 150 Pa",
            ),
            Self::SafetyFactorFos => lang.pick(
                "권장: 일반 제품 FoS ≥ 1.5, 고신뢰·전장 ≥ 2.0",
                "Guide: Commercial FoS ≥ 1.5, automotive ≥ 2.0",
            ),
            Self::CpkYield => lang.pick(
                "권장: Cpk ≥ 1.33 (불량률 약 0.006% 이하 / 99.99% 합격)",
                "Guide: Cpk ≥ 1.33 (~99.99% yield)",
            ),
            Self::Exergy => lang.pick(
                "활용: 손실 막대가 가장 큰 부품(보통 보일러·열교환기)부터 개선하세요.",
                "Tip: Upgrade the component with the tallest loss bar first.",
            ),
            Self::PsychroHvac => lang.pick(
                "참고: 1평 = 약 3.3 m², 통상 1 m²당 약 100~140 W 냉방 부하",
                "Tip: Allow roughly 100–140 W of cooling per m² of floor area",
            ),
            Self::HeatExchangerNtu => lang.pick(
                "권장: 대향류(Counter-flow) 배치 시 보통 ε = 0.6~0.85 달성",
                "Guide: Counter-flow layouts typically reach ε = 0.60–0.85",
            ),
            Self::CadImport => lang.pick(
                "지원 형식: .stp/.step, .igs/.iges, .stl, .obj, Kreate 네이티브",
                "Formats: .stp/.step, .igs/.iges, .stl, .obj, Kreate native",
            ),
            Self::SurfaceRadiation => lang.pick(
                "빠른 기준: 흑색 아노다이징 0.88 · ABS 플라스틱 0.92 · 광택 금속 0.09",
                "Quick ref: Black anodized 0.88 · ABS 0.92 · Polished metal 0.09",
            ),
        }
    }
}

/// Renders a crisp compact `20x20` `[?]` button that opens the interactive glossary modal.
pub fn draw_help_button(
    ui: &mut Ui,
    active_topic: &mut Option<HelpTopic>,
    topic: HelpTopic,
    lang: Lang,
) {
    let btn = egui::Button::new(
        RichText::new("?")
            .size(11.0)
            .strong()
            .color(Color32::from_rgb(125, 211, 252)),
    )
    .fill(Color32::from_rgb(20, 34, 54))
    .stroke(Stroke::new(0.9, Color32::from_rgb(56, 130, 198)))
    .corner_radius(egui::CornerRadius::same(10))
    .min_size(Vec2::new(20.0, 20.0));
    if ui
        .add(btn)
        .on_hover_text(format!(
            "{}\n{}",
            topic.title(lang),
            lang.pick(
                "클릭하면 쉬운 설명과 기준치를 볼 수 있습니다.",
                "Click for plain-language guide."
            )
        ))
        .clicked()
    {
        *active_topic = Some(topic);
    }
}

/// Foreground modal displaying the selected `HelpTopic`.
pub fn draw_help_modal(ctx: &egui::Context, state: &mut AppState) {
    let Some(topic) = state.active_help_topic else {
        return;
    };
    let lang = state.lang;
    let mut open = true;
    egui::Window::new(format!("◎ {}", topic.title(lang)))
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
        .default_width(420.0)
        .show(ctx, |ui| {
            ui.set_max_width((ctx.content_rect().width() - 40.0).clamp(260.0, 440.0));
            ui.label(
                RichText::new(topic.summary(lang))
                    .size(13.0)
                    .color(Color32::from_rgb(232, 240, 250)),
            );
            ui.add_space(8.0);
            egui::Frame::NONE
                .fill(Color32::from_rgb(18, 30, 46))
                .stroke(Stroke::new(0.9, Color32::from_rgb(52, 86, 128)))
                .corner_radius(egui::CornerRadius::same(6))
                .inner_margin(egui::Margin::same(10))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(topic.analogy(lang))
                            .size(12.0)
                            .color(Color32::from_rgb(147, 197, 253)),
                    );
                });
            ui.add_space(6.0);
            ui.label(
                RichText::new(format!("★ {}", topic.rule_of_thumb(lang)))
                    .size(12.0)
                    .strong()
                    .color(Color32::from_rgb(52, 211, 153)),
            );
            ui.add_space(10.0);
            if ui
                .button(RichText::new(lang.pick("닫기", "Close")).strong())
                .clicked()
            {
                state.active_help_topic = None;
            }
        });
    if !open {
        state.active_help_topic = None;
    }
}

/// Categorized material selector displaying Korean/English names, thermal conductivity stars,
/// relative cost tier, and hover details (max service temp & density).
pub fn draw_categorized_material_combo(
    ui: &mut Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    width: f32,
    mat: &mut SolidMaterialId,
    allow_custom: bool,
    lang: Lang,
) -> bool {
    let is_ko = lang == Lang::Ko;
    let selected_label = if *mat == SolidMaterialId::Custom {
        mat.display_name(is_ko)
    } else {
        format!("{} {}", mat.display_name(is_ko), mat.conductivity_stars())
    };
    let mut changed = false;
    egui::ComboBox::from_id_salt(id_salt)
        .width(width)
        .selected_text(RichText::new(selected_label).size(11.5))
        .show_ui(ui, |ui| {
            ui.set_min_width(width.max(250.0));
            for cat in MaterialCategory::ALL {
                let items: Vec<SolidMaterialId> = SolidMaterialId::PRESETS
                    .into_iter()
                    .filter(|m| m.category() == cat)
                    .collect();
                if items.is_empty() {
                    continue;
                }
                ui.add_space(3.0);
                ui.label(
                    RichText::new(format!(
                        "▪ {}",
                        if is_ko {
                            cat.label_ko()
                        } else {
                            cat.label_en()
                        }
                    ))
                    .size(10.5)
                    .strong()
                    .color(Color32::from_rgb(125, 211, 252)),
                );
                for candidate in items {
                    let info = SolidMaterial::preset(candidate);
                    let cost = candidate.relative_cost_tier();
                    let cost_tag = if cost <= 1.2 {
                        "$"
                    } else if cost <= 3.0 {
                        "$$"
                    } else {
                        "$$$"
                    };
                    let row = format!(
                        "{}  {}  ({cost_tag})",
                        candidate.display_name(is_ko),
                        candidate.conductivity_stars()
                    );
                    let hover = if is_ko {
                        format!(
                            "열전도율 k = {:.1} W/(m·K)\n최고 사용온도 = {:.0} °C · 밀도 = {:.0} kg/m³\n상대 단가 지수 = ×{cost:.1}",
                            info.k_300_w_m_k,
                            info.max_service_t_k - 273.15,
                            info.rho_kg_m3
                        )
                    } else {
                        format!(
                            "Conductivity k = {:.1} W/(m·K)\nMax temp = {:.0} °C · Density = {:.0} kg/m³\nCost tier = ×{cost:.1}",
                            info.k_300_w_m_k,
                            info.max_service_t_k - 273.15,
                            info.rho_kg_m3
                        )
                    };
                    if ui
                        .selectable_value(mat, candidate, row)
                        .on_hover_text(hover)
                        .changed()
                    {
                        changed = true;
                    }
                }
            }
            if allow_custom {
                ui.separator();
                if ui
                    .selectable_value(mat, SolidMaterialId::Custom, SolidMaterialId::Custom.display_name(is_ko))
                    .changed()
                {
                    changed = true;
                }
            }
        });
    changed
}

/// Renders the plain-language traffic-light diagnosis card inside 3D Step 3.
pub fn draw_plain_language_diagnosis_card(
    ui: &mut Ui,
    state: &mut AppState,
    sol: &ThermalSolution3D,
    lang: Lang,
) {
    let diag = build_plain_language_diagnosis(&state.scene_3d, sol, state.prev_t_max_c);
    let (accent, bg) = match diag.level {
        PlainVerdictLevel::Safe => (
            Color32::from_rgb(52, 211, 153),
            Color32::from_rgb(13, 30, 26),
        ),
        PlainVerdictLevel::Caution => (
            Color32::from_rgb(251, 191, 36),
            Color32::from_rgb(33, 27, 14),
        ),
        PlainVerdictLevel::Danger => (
            Color32::from_rgb(248, 113, 113),
            Color32::from_rgb(38, 18, 22),
        ),
    };

    egui::Frame::NONE
        .fill(bg)
        .stroke(Stroke::new(1.2, accent))
        .corner_radius(egui::CornerRadius::same(8))
        .inner_margin(egui::Margin::same(10))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!(
                        "● {}",
                        if lang == Lang::Ko {
                            diag.level.label_ko()
                        } else {
                            diag.level.label_en()
                        }
                    ))
                    .strong()
                    .size(12.0)
                    .color(accent),
                );
                if let Some(ref delta) = if lang == Lang::Ko {
                    &diag.before_after_ko
                } else {
                    &diag.before_after_en
                } {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(delta)
                                .size(10.5)
                                .strong()
                                .color(Color32::from_rgb(147, 197, 253)),
                        );
                    });
                }
            });
            ui.add_space(4.0);
            ui.label(
                RichText::new(if lang == Lang::Ko {
                    &diag.headline_ko
                } else {
                    &diag.headline_en
                })
                .size(12.0)
                .strong()
                .color(Color32::from_rgb(241, 245, 249)),
            );
            ui.add_space(5.0);
            let rows = [
                (
                    lang.pick("접촉 안전", "Touch Safety"),
                    if lang == Lang::Ko {
                        diag.touch_safety_ko.as_str()
                    } else {
                        diag.touch_safety_en.as_str()
                    },
                ),
                (
                    lang.pick("팬 · 소음", "Cooling / Noise"),
                    if lang == Lang::Ko {
                        diag.cooling_noise_ko.as_str()
                    } else {
                        diag.cooling_noise_en.as_str()
                    },
                ),
                (
                    lang.pick("전력 여유", "Headroom"),
                    if lang == Lang::Ko {
                        diag.headroom_ko.as_str()
                    } else {
                        diag.headroom_en.as_str()
                    },
                ),
            ];
            for (k, v) in rows {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!("▪ {k}:"))
                            .size(11.0)
                            .strong()
                            .color(Color32::from_rgb(148, 163, 184)),
                    );
                    ui.label(
                        RichText::new(v)
                            .size(11.0)
                            .color(Color32::from_rgb(226, 232, 240)),
                    );
                });
            }
            ui.add_space(4.0);
            ui.label(
                RichText::new(lang.pick("추천 다음 행동:", "Recommended Next Steps:"))
                    .size(11.0)
                    .strong()
                    .color(accent),
            );
            let acts = if lang == Lang::Ko {
                &diag.actions_ko
            } else {
                &diag.actions_en
            };
            for (idx, act) in acts.iter().take(3).enumerate() {
                ui.label(
                    RichText::new(format!("{}. {act}", idx + 1))
                        .size(10.8)
                        .color(Color32::from_rgb(203, 213, 225)),
                );
            }
        });
}

/// Saved design snapshot for side-by-side "안 A / 안 B / 안 C / 안 D" comparison.
#[derive(Clone, Debug)]
pub struct DesignSnapshot {
    pub label: String,
    /// Slot letter index (0 = A), stable while other snapshots are removed.
    pub slot: usize,
    pub state: SceneSnapshot,
    pub t_max_c: f64,
    pub mass_g: f64,
    /// False if a part is an open mesh, so that the mass is only an estimate.
    pub mass_is_exact: bool,
    pub rel_cost_score: f64,
    pub r_theta_k_w: Option<f64>,
}

/// Volume enclosed by a mesh and whether the mesh is closed. For an open mesh the volume (taken
/// around its centre) is only an estimate.
fn mesh_volume_m3(mesh: &TriMesh) -> (f64, bool) {
    let (mn, mx) = mesh.bounds();
    let c: [f64; 3] = std::array::from_fn(|a| 0.5 * (mn[a] as f64 + mx[a] as f64));
    let at = |i: u32| -> glam::DVec3 {
        let v = mesh.positions[i as usize];
        glam::DVec3::from_array(std::array::from_fn(|a| v[a] as f64 - c[a]))
    };
    let (mut six_v, mut area, mut area_vec) = (0.0, 0.0, glam::DVec3::ZERO);
    for &[i, j, k] in &mesh.indices {
        let (a, b, c) = (at(i), at(j), at(k));
        let n = (b - a).cross(c - a);
        six_v += a.dot(n);
        area += n.length();
        area_vec += n;
    }
    // The outward area vectors of a closed surface cancel.
    let closed = area > 0.0 && area_vec.length() < 1e-3 * area;
    (six_v.abs() / 6.0, closed)
}

/// Estimates assembly total mass `[g]` and relative material cost score across all bodies.
pub fn compute_scene_mass_and_cost(scene: &ThermalScene3D) -> (f64, f64) {
    let mut mass_kg = 0.0_f64;
    let mut cost_score = 0.0_f64;
    for body in &scene.bodies {
        let vol_m3 = match body.shape {
            VolumeShape::Box { min, max } => {
                let dx = (max[0] - min[0]).abs() as f64;
                let dy = (max[1] - min[1]).abs() as f64;
                let dz = (max[2] - min[2]).abs() as f64;
                dx * dy * dz
            }
            VolumeShape::CylinderZ {
                z0,
                z1,
                r_inner,
                r_outer,
                ..
            } => {
                let h = (z1 - z0).abs() as f64;
                let ri = r_inner.max(0.0) as f64;
                let ro = r_outer.max(ri as f32) as f64;
                std::f64::consts::PI * (ro * ro - ri * ri) * h
            }
            VolumeShape::CustomMesh => mesh_volume_m3(&body.mesh).0,
        };
        let mat = body
            .custom_material
            .clone()
            .unwrap_or_else(|| SolidMaterial::preset(body.material));
        let body_kg = vol_m3 * mat.rho_kg_m3;
        mass_kg += body_kg;
        cost_score += body_kg * body.material.relative_cost_tier() * 100.0;
    }
    (mass_kg * 1000.0, cost_score)
}

/// Captures the current scene & solved temperature as a comparison snapshot (max 4).
pub fn capture_design_snapshot(state: &mut AppState) {
    let Some(sol) = state.current_solution() else {
        return;
    };
    let slot_names_ko = ["안 A", "안 B", "안 C", "안 D"];
    let slot_names_en = ["Opt A", "Opt B", "Opt C", "Opt D"];
    if state.design_snapshots.len() >= 4 {
        state.design_snapshots.remove(0);
    }
    let idx = (0..4)
        .find(|i| state.design_snapshots.iter().all(|s| s.slot != *i))
        .unwrap_or(0);
    let base_lbl = if state.lang == Lang::Ko {
        slot_names_ko[idx]
    } else {
        slot_names_en[idx]
    };
    let mat_hint = state
        .scene_3d
        .bodies
        .iter()
        .find(|b| {
            b.name.to_ascii_lowercase().contains("base")
                || b.name.to_ascii_lowercase().contains("case")
        })
        .or_else(|| state.scene_3d.bodies.first())
        .map(|b| b.material.display_name(state.lang == Lang::Ko))
        .unwrap_or_default();
    let (mass_g, rel_cost_score) = compute_scene_mass_and_cost(&state.scene_3d);
    let snap = DesignSnapshot {
        label: format!("{base_lbl} · {mat_hint}"),
        slot: idx,
        state: state.scene_snapshot(),
        t_max_c: sol.t_max_k - 273.15,
        mass_g,
        mass_is_exact: state
            .scene_3d
            .bodies
            .iter()
            .all(|b| !matches!(b.shape, VolumeShape::CustomMesh) || mesh_volume_m3(&b.mesh).1),
        rel_cost_score,
        r_theta_k_w: sol.r_theta_ja_k_w,
    };
    state.design_snapshots.push(snap);
    state.status_toast = if state.lang == Lang::Ko {
        format!(
            "비교안 저장 완료 ({}/4): {base_lbl}",
            state.design_snapshots.len()
        )
    } else {
        format!(
            "Saved design snapshot ({}/4): {base_lbl}",
            state.design_snapshots.len()
        )
    };
}

/// Renders the side-by-side comparison card for saved design snapshots (`안 A`–`안 D`).
pub fn draw_design_compare_card(ui: &mut Ui, state: &mut AppState, lang: Lang) {
    if state.design_snapshots.is_empty() {
        return;
    }
    let best_temp_idx = state
        .design_snapshots
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.t_max_c.total_cmp(&b.1.t_max_c))
        .map(|(i, _)| i);
    let best_mass_idx = state
        .design_snapshots
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.mass_g.total_cmp(&b.1.mass_g))
        .map(|(i, _)| i);
    let max_t = state
        .design_snapshots
        .iter()
        .map(|s| s.t_max_c)
        .fold(1.0_f64, f64::max);

    let mut apply_idx: Option<usize> = None;
    let mut remove_idx: Option<usize> = None;

    egui::Frame::NONE
        .fill(Color32::from_rgb(16, 24, 38))
        .stroke(Stroke::new(1.0, Color32::from_rgb(56, 84, 122)))
        .corner_radius(egui::CornerRadius::same(8))
        .inner_margin(egui::Margin::same(10))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(
                        lang.pick("▣ 비교안 A/B/C/D 요약", "▣ Design Snapshot Compare (A–D)"),
                    )
                    .strong()
                    .size(12.0)
                    .color(Color32::from_rgb(226, 232, 240)),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .small_button(lang.pick("+ 현재안 추가", "+ Add Current"))
                        .clicked()
                    {
                        capture_design_snapshot(state);
                    }
                });
            });
            ui.add_space(4.0);
            for (idx, snap) in state.design_snapshots.iter().enumerate() {
                egui::Frame::NONE
                    .fill(Color32::from_rgb(20, 30, 46))
                    .corner_radius(egui::CornerRadius::same(6))
                    .inner_margin(egui::Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(&snap.label)
                                    .size(11.0)
                                    .strong()
                                    .color(Color32::from_rgb(241, 245, 249)),
                            );
                            if best_temp_idx == Some(idx) {
                                ui.label(
                                    RichText::new(lang.pick("★ 최저온도", "★ Coolest"))
                                        .size(10.0)
                                        .strong()
                                        .color(Color32::from_rgb(52, 211, 153)),
                                );
                            }
                            if best_mass_idx == Some(idx) {
                                ui.label(
                                    RichText::new(lang.pick("★ 최경량", "★ Lightest"))
                                        .size(10.0)
                                        .strong()
                                        .color(Color32::from_rgb(56, 189, 248)),
                                );
                            }
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.small_button("×").clicked() {
                                        remove_idx = Some(idx);
                                    }
                                    if ui.small_button(lang.pick("적용", "Apply")).clicked() {
                                        apply_idx = Some(idx);
                                    }
                                },
                            );
                        });
                        let ratio = (snap.t_max_c / max_t).clamp(0.1, 1.0) as f32;
                        let bar_color = if best_temp_idx == Some(idx) {
                            Color32::from_rgb(52, 211, 153)
                        } else {
                            Color32::from_rgb(251, 146, 60)
                        };
                        let (rect, _) = ui.allocate_exact_size(
                            Vec2::new(ui.available_width().max(80.0), 6.0),
                            egui::Sense::hover(),
                        );
                        ui.painter()
                            .rect_filled(rect, 3.0, Color32::from_rgb(30, 41, 59));
                        let mut fill_r = rect;
                        fill_r.max.x = rect.min.x + rect.width() * ratio;
                        ui.painter().rect_filled(fill_r, 3.0, bar_color);
                        ui.label(
                            RichText::new(format!(
                                "{:.1}°C  ·  {}{:.0} g  ·  {} {:.1}",
                                snap.t_max_c,
                                if snap.mass_is_exact { "" } else { "≈" },
                                snap.mass_g,
                                lang.pick("소재비용지수", "CostIdx"),
                                snap.rel_cost_score
                            ))
                            .size(10.2)
                            .color(Color32::from_rgb(186, 200, 218)),
                        );
                    });
                ui.add_space(3.0);
            }
        });

    if let Some(idx) = apply_idx {
        if let Some(snap) = state.design_snapshots.get(idx).cloned() {
            state.push_undo_snapshot();
            state.restore_snapshot(snap.state);
            state.status_toast = if lang == Lang::Ko {
                format!("비교안 '{}' 적용 후 재해석 중...", snap.label)
            } else {
                format!("Applied '{}' and re-solving...", snap.label)
            };
        }
    }
    if let Some(idx) = remove_idx {
        if idx < state.design_snapshots.len() {
            state.design_snapshots.remove(idx);
        }
    }
}

/// 3-step CAD Import Thermal Setup Wizard state (auto-triggered in Beginner mode).
#[derive(Clone, Debug)]
pub struct CadImportWizardState {
    pub step: usize,
    pub heat_body_idx: usize,
    pub heat_material: SolidMaterialId,
    pub heat_power_w: f64,
    pub cooling_preset: CoolingEnvironmentPreset,
    pub target_temp_c: f64,
    /// Part the importer assumed to be the heat source.
    pub assumed_body_idx: usize,
}

impl CadImportWizardState {
    pub fn from_scene(scene: &ThermalScene3D) -> Self {
        let heat_body_idx = scene
            .bodies
            .iter()
            .position(|b| b.heat_power_w > 0.0)
            .unwrap_or(0);
        let (heat_material, heat_power_w) = scene
            .bodies
            .get(heat_body_idx)
            .map(|b| {
                let q = b.heat_power_w;
                (b.material, if q > 0.0 { q } else { 20.0 })
            })
            .unwrap_or((SolidMaterialId::SiliconDie, 50.0));
        Self {
            step: 0,
            heat_body_idx,
            assumed_body_idx: heat_body_idx,
            heat_material,
            heat_power_w,
            cooling_preset: CoolingEnvironmentPreset::from_h(scene.h_conv_w_m2_k),
            target_temp_c: scene.criteria.target_max_temp_c.unwrap_or(80.0),
        }
    }
}

impl CadImportWizardState {
    /// Writes the answers into the scene.
    fn apply_to(&self, scene: &mut ThermalScene3D) {
        // With a single source the wizard moves it; the importer's guess must not keep heating.
        let single = scene.bodies.iter().filter(|b| b.heat_power_w > 0.0).count() == 1;
        if single && self.assumed_body_idx != self.heat_body_idx {
            if let Some(old) = scene.bodies.get_mut(self.assumed_body_idx) {
                old.heat_power_w = 0.0;
            }
        }
        if let Some(body) = scene.bodies.get_mut(self.heat_body_idx) {
            if body.material != self.heat_material {
                body.material = self.heat_material;
                // A leftover custom definition would win over the chosen material.
                body.custom_material = None;
            }
            body.heat_power_w = self.heat_power_w;
        }
        // Keep an exact h that already belongs to the chosen class.
        if CoolingEnvironmentPreset::from_h(scene.h_conv_w_m2_k) != self.cooling_preset {
            scene.h_conv_w_m2_k = self.cooling_preset.effective_h();
        }
        scene.criteria.target_max_temp_c = Some(self.target_temp_c);
    }
}

/// Renders the foreground 3-step CAD Import Thermal Wizard modal.
pub fn draw_cad_import_wizard_modal(ctx: &egui::Context, state: &mut AppState) {
    let Some(mut wiz) = state.cad_import_wizard.clone() else {
        return;
    };
    let lang = state.lang;
    let mut keep_open = true;
    let mut close_wiz = false;
    let mut finish_now = false;

    egui::Window::new(lang.pick(
        "◎ 3D CAD 열해석 빠른 마법사",
        "◎ 3D CAD Thermal Setup Wizard",
    ))
    .open(&mut keep_open)
    .collapsible(false)
    .resizable(false)
    .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
    .default_width(460.0)
    .show(ctx, |ui| {
        ui.set_max_width((ctx.content_rect().width() - 36.0).clamp(270.0, 470.0));
        ui.horizontal(|ui| {
            for (i, title) in [
                lang.pick("1. 발열 부품", "1. Heat Part"),
                lang.pick("2. 발열량(W)", "2. Power (W)"),
                lang.pick("3. 냉각·목표", "3. Cooling"),
            ]
            .into_iter()
            .enumerate()
            {
                let active = wiz.step == i;
                ui.label(
                    RichText::new(if active {
                        format!("● {title}")
                    } else {
                        format!("○ {title}")
                    })
                    .size(11.5)
                    .strong()
                    .color(if active {
                        Color32::from_rgb(56, 189, 248)
                    } else {
                        Color32::from_rgb(148, 163, 184)
                    }),
                );
            }
        });
        ui.separator();
        ui.add_space(6.0);

        match wiz.step {
            0 => {
                ui.label(
                    RichText::new(lang.pick(
                        "열이 발생하는 부품(칩·발열체 등)과 재질을 고르세요.",
                        "Select the main heat-generating body and its material.",
                    ))
                    .size(12.2),
                );
                ui.add_space(6.0);
                let names: Vec<String> = state
                    .scene_3d
                    .bodies
                    .iter()
                    .map(|b| b.name.clone())
                    .collect();
                let cur_name = names
                    .get(wiz.heat_body_idx)
                    .cloned()
                    .unwrap_or_else(|| "Body 0".into());
                egui::ComboBox::from_id_salt("cad_wiz_body")
                    .width(ui.available_width().min(320.0))
                    .selected_text(cur_name)
                    .show_ui(ui, |ui| {
                        for (i, nm) in names.iter().enumerate() {
                            if ui.selectable_value(&mut wiz.heat_body_idx, i, nm).changed() {
                                if let Some(b) = state.scene_3d.bodies.get(i) {
                                    wiz.heat_material = b.material;
                                }
                            }
                        }
                    });
                ui.add_space(8.0);
                ui.label(
                    RichText::new(lang.pick("부품 재질", "Body Material"))
                        .size(11.5)
                        .strong(),
                );
                draw_categorized_material_combo(
                    ui,
                    "cad_wiz_mat",
                    ui.available_width().min(320.0),
                    &mut wiz.heat_material,
                    false,
                    lang,
                );
            }
            1 => {
                ui.label(
                    RichText::new(lang.pick(
                        "해당 부품의 예상 발열량(전력 손실)을 입력하세요.",
                        "Enter the expected heat dissipation of the selected body.",
                    ))
                    .size(12.2),
                );
                ui.add_space(6.0);
                const Q_CHIPS: [PresetChip<'static>; 4] = [
                    PresetChip::new("20W", 20.0),
                    PresetChip::new("50W", 50.0),
                    PresetChip::new("65W", 65.0),
                    PresetChip::new("120W", 120.0),
                ];
                SmartParam::new(
                    "cad_wiz_q",
                    lang.pick("발열량 Q", "Heat Power Q"),
                    &mut wiz.heat_power_w,
                    1.0..=500.0,
                    5.0,
                    50.0,
                )
                .unit(" W", UnitDomain::PowerW)
                .presets(&Q_CHIPS)
                .show(ui, lang);
            }
            _ => {
                ui.label(
                    RichText::new(lang.pick(
                        "실제 사용 환경에 가까운 냉각 방식과 목표 온도를 고르세요.",
                        "Pick the cooling environment and maximum allowable temperature.",
                    ))
                    .size(12.2),
                );
                ui.add_space(6.0);
                for cp in CoolingEnvironmentPreset::ALL {
                    ui.radio_value(
                        &mut wiz.cooling_preset,
                        cp,
                        format!("{}  ({})", cp.label(lang), cp.whitebox_badge()),
                    );
                }
                ui.add_space(6.0);
                SmartParam::new(
                    "cad_wiz_tgt",
                    lang.pick("목표 최고온도", "Target Max Temp"),
                    &mut wiz.target_temp_c,
                    40.0..=200.0,
                    5.0,
                    80.0,
                )
                .unit(" °C", UnitDomain::TempC)
                .show(ui, lang);
            }
        }

        ui.add_space(12.0);
        ui.horizontal(|ui| {
            if ui.button(lang.pick("건너뛰기", "Skip")).clicked() {
                close_wiz = true;
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if wiz.step < 2 {
                    if ui
                        .button(RichText::new(lang.pick("다음 →", "Next →")).strong())
                        .clicked()
                    {
                        wiz.step += 1;
                    }
                } else if ui
                    .button(
                        RichText::new(lang.pick("▶ 적용하고 해석 시작", "▶ Apply & Solve"))
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .clicked()
                {
                    finish_now = true;
                    close_wiz = true;
                }
                if wiz.step > 0 && ui.button(lang.pick("← 이전", "← Back")).clicked() {
                    wiz.step -= 1;
                }
            });
        });
    });

    if finish_now {
        state.push_undo_snapshot();
        wiz.apply_to(&mut state.scene_3d);
        state.cooling_preset = wiz.cooling_preset;
        state.target_temp_goal_c = wiz.target_temp_c;
        state.mesh_dirty_gpu = true;
        state.start_3d_solver_async();
        state.status_toast = lang
            .pick(
                "CAD 마법사 설정 완료 — 3D 열해석 실행 중...",
                "CAD wizard applied — solving 3D thermal field...",
            )
            .into();
    }

    state.cad_import_wizard = if keep_open && !close_wiz {
        Some(wiz)
    } else {
        None
    };
}

/// Purpose-driven Home Launcher Modal (shown via `[◎ 홈]` button or non-headless startup).
pub fn draw_home_launcher_modal(ctx: &egui::Context, state: &mut AppState) {
    if !state.home_launcher_open {
        return;
    }
    let lang = state.lang;
    let mut open = true;
    let mut close_now = false;
    let screen_w = ctx.content_rect().width();
    let max_w = (screen_w - 32.0).clamp(290.0, 740.0);

    egui::Window::new(lang.pick("◎ KThermo 작업 시작 홈", "◎ KThermo Workspace Home"))
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
        .default_width(max_w)
        .show(ctx, |ui| {
            ui.set_max_width(max_w);
            ScrollArea::vertical().max_height((ctx.content_rect().height() - 120.0).max(260.0)).show(ui, |ui| {
                ui.label(
                    RichText::new(lang.pick(
                        "무엇을 확인하고 싶으신가요? 목적을 고르면 바로 알맞은 예제와 도구가 열립니다.",
                        "What would you like to analyze? Pick a goal to jump straight into a ready workspace.",
                    ))
                    .size(12.5)
                    .color(Color32::from_rgb(203, 213, 225)),
                );
                ui.add_space(8.0);

                // Autosave recovery banner
                if state.has_autosave && state.undo_stack.is_empty() {
                    egui::Frame::NONE
                        .fill(Color32::from_rgb(18, 36, 30))
                        .stroke(Stroke::new(1.0, Color32::from_rgb(52, 211, 153)))
                        .corner_radius(egui::CornerRadius::same(8))
                        .inner_margin(egui::Margin::same(8))
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new(lang.pick(
                                        "● 이전 자동저장 작업이 있습니다.",
                                        "● Autosaved session available.",
                                    ))
                                    .strong()
                                    .color(Color32::from_rgb(110, 231, 183)),
                                );
                                if ui
                                    .button(lang.pick("↺ 이어서 작업하기", "↺ Resume Session"))
                                    .clicked()
                                    && state.restore_autosave()
                                {
                                    close_now = true;
                                }
                            });
                        });
                    ui.add_space(8.0);
                }

                // 6 Purpose cards (2 cols on desktop, 1 col on narrow)
                let cols = if max_w >= 540.0 { 2 } else { 1 };
                let cards: [(&str, &str, &str, &str, u8); 6] = [
                    (
                        "▣ 3D CAD 파일 불러오기",
                        "내 STEP/STL/OBJ/Kreate 파일에 발열과 냉각을 쉽게 지정",
                        "▣ Import 3D CAD",
                        "Load STEP/STL/OBJ/Kreate and run the 3-step setup wizard",
                        0,
                    ),
                    (
                        "🎯 방열판·CPU 자동 냉각 설계",
                        "목표 온도만 입력하면 핀·재질·팬 조건을 자동 추천",
                        "🎯 CPU Heatsink Auto-Tune",
                        "Set target °C and let KThermo recommend fins, material & fan",
                        1,
                    ),
                    (
                        "🔥 충전기 · LED · 노트북 · 제어함",
                        "실생활 4대 전자제품 시나리오 즉시 체험 및 표면 화상 점검",
                        "🔥 Charger · LED · Laptop · Drive",
                        "Explore 4 real-world product presets and touch-safety checks",
                        2,
                    ),
                    (
                        "⚠ EV 배터리 급속충전 · 열폭주 안전",
                        "원통형 셀 핫스팟과 수냉 플레이트 편차 검증",
                        "⚠ EV Battery Safety",
                        "Inspect 21700 cell hotspots and liquid cold-plate cooling",
                        3,
                    ),
                    (
                        "❄ 실내 냉방 · 에어컨 용량 산정",
                        "면적(m²/평)과 목표 온도만으로 냉방 kW·제습량 계산",
                        "❄ HVAC Room Sizing",
                        "Compute cooling kW & dehumidification from room area",
                        4,
                    ),
                    (
                        "🌀 발전 · 냉동 사이클 효율 분석",
                        "랭킨·브레이턴·냉동 사이클 효율과 손실 원인 파악",
                        "🌀 Power / HVAC Cycles",
                        "Evaluate Rankine, Brayton & refrigeration cycle efficiency",
                        5,
                    ),
                ];

                let mut chosen_action: Option<u8> = None;
                let mut preset_click: Option<ThermalPreset3D> = None;

                egui::Grid::new("home_launcher_grid")
                    .num_columns(cols)
                    .spacing([10.0, 8.0])
                    .show(ui, |ui| {
                        let card_w = if cols == 2 {
                            (max_w - 36.0) * 0.5
                        } else {
                            max_w - 24.0
                        };
                        for (i, (t_ko, d_ko, t_en, d_en, act)) in cards.into_iter().enumerate() {
                            egui::Frame::NONE
                                .fill(Color32::from_rgb(19, 28, 44))
                                .stroke(Stroke::new(1.0, Color32::from_rgb(45, 64, 92)))
                                .corner_radius(egui::CornerRadius::same(8))
                                .inner_margin(egui::Margin::same(10))
                                .show(ui, |ui| {
                                    ui.set_width((card_w - 22.0).max(160.0));
                                    ui.label(
                                        RichText::new(lang.pick(t_ko, t_en))
                                            .strong()
                                            .size(12.2)
                                            .color(Color32::from_rgb(241, 245, 249)),
                                    );
                                    ui.label(
                                        RichText::new(lang.pick(d_ko, d_en))
                                            .size(10.8)
                                            .color(Color32::from_rgb(168, 184, 206)),
                                    );
                                    ui.add_space(4.0);
                                    if act == 2 {
                                        ui.horizontal_wrapped(|ui| {
                                            for (p, lbl_ko, lbl_en) in [
                                                (ThermalPreset3D::SealedChargerAdapter, "충전기", "Charger"),
                                                (ThermalPreset3D::HighPowerLedLamp, "LED", "LED"),
                                                (ThermalPreset3D::LaptopHeatpipeCooler, "노트북", "Laptop"),
                                                (ThermalPreset3D::MotorDriverEnclosure, "제어함", "Drive"),
                                                (ThermalPreset3D::MultiChipPcb, "PCB", "PCB"),
                                            ] {
                                                if ui.small_button(lang.pick(lbl_ko, lbl_en)).clicked() {
                                                    preset_click = Some(p);
                                                }
                                            }
                                        });
                                    } else if ui
                                        .small_button(lang.pick("시작하기 →", "Open →"))
                                        .clicked()
                                    {
                                        chosen_action = Some(act);
                                    }
                                });
                            if cols == 1 || i % 2 == 1 {
                                ui.end_row();
                            }
                        }
                    });

                if let Some(p) = preset_click {
                    state.select_3d_preset(p);
                    state.tab = WorkspaceTab::Thermal3D;
                    close_now = true;
                }
                if let Some(act) = chosen_action {
                    match act {
                        0 => {
                            #[cfg(not(target_os = "android"))]
                            if let Some(path) = rfd::FileDialog::new()
                                .add_filter("3D CAD / Kreate", crate::ui::CAD_EXTENSIONS)
                                .pick_file()
                            {
                                state.load_mesh_file(&path);
                                state.tab = WorkspaceTab::Thermal3D;
                                close_now = true;
                            }
                            #[cfg(target_os = "android")]
                            {
                                if !crate::android_bridge::request_open_mesh_file() {
                                    state.status_toast = lang
                                        .pick(
                                            "Android 파일 피커를 열 수 없습니다.",
                                            "Cannot open the Android file picker.",
                                        )
                                        .into();
                                }
                                state.tab = WorkspaceTab::Thermal3D;
                                close_now = true;
                            }
                        }
                        1 => {
                            state.select_3d_preset(ThermalPreset3D::CpuFinnedHeatsink);
                            state.tab = WorkspaceTab::Thermal3D;
                            close_now = true;
                        }
                        3 => {
                            state.select_3d_preset(ThermalPreset3D::BatteryPackCooling);
                            state.tab = WorkspaceTab::CommercialCae;
                            state.cae.sub_tab = CommercialSubTab::Multiphysics;
                            close_now = true;
                        }
                        4 => {
                            state.tab = WorkspaceTab::PropsAndHx;
                            close_now = true;
                        }
                        5 => {
                            state.tab = WorkspaceTab::Cycles;
                            close_now = true;
                        }
                        _ => {}
                    }
                }

                // Recent projects list (up to 4)
                if !state.recent_projects.is_empty() {
                    ui.add_space(10.0);
                    ui.separator();
                    ui.label(
                        RichText::new(lang.pick("최근 프로젝트", "Recent Projects"))
                            .size(11.5)
                            .strong()
                            .color(Color32::from_rgb(148, 163, 184)),
                    );
                    let mut reopen_path: Option<String> = None;
                    for entry in state.recent_projects.iter().take(4) {
                        ui.horizontal(|ui| {
                            if ui
                                .button(format!("▣ {}", entry.name))
                                .on_hover_text(&entry.path)
                                .clicked()
                            {
                                reopen_path = Some(entry.path.clone());
                            }
                        });
                    }
                    #[cfg(not(target_os = "android"))]
                    if let Some(path) = reopen_path {
                        close_now |= state.open_project_file(std::path::Path::new(&path));
                    }
                    #[cfg(target_os = "android")]
                    let _ = reopen_path;
                }

                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button(lang.pick("현재 작업으로 닫기", "Dismiss")).clicked() {
                            close_now = true;
                        }
                    });
                });
            });
        });

    if !open || close_now {
        state.home_launcher_open = false;
    }
}

/// Offline natural-language assistant message entry.
#[derive(Clone, Debug)]
pub struct AssistantMessage {
    pub is_user: bool,
    pub text: String,
}

/// Numbers in a command. A minus sign counts only in front of a separate number ("-10도"), not in
/// a range ("65-70"), and commas may group thousands ("1,200").
fn extract_numbers(s: &str) -> Vec<f64> {
    let ch: Vec<char> = s.chars().collect();
    let digit = |i: usize| ch.get(i).is_some_and(char::is_ascii_digit);
    let mut out = Vec::new();
    let mut i = 0;
    while i < ch.len() {
        if !digit(i) {
            i += 1;
            continue;
        }
        let negative = i > 0
            && matches!(ch[i - 1], '-' | '−')
            && (i < 2 || !(ch[i - 2].is_alphanumeric() || ch[i - 2] == '.'));
        let mut num = String::from(if negative { "-" } else { "" });
        let mut dot = false;
        while i < ch.len() {
            if digit(i) {
                num.push(ch[i]);
            } else if ch[i] == '.' && !dot && digit(i + 1) {
                num.push('.');
                dot = true;
            } else if !(ch[i] == ',' && !dot && (1..4).all(|k| digit(i + k)) && !digit(i + 4)) {
                break;
            }
            i += 1;
        }
        out.extend(num.parse::<f64>().ok());
    }
    out
}

/// Solves the changed scene for an assistant reply: peak temperature or the reason it failed.
fn solve_for_reply(state: &mut AppState) -> Result<f64, String> {
    match (state.run_3d_solver(), &state.solution_3d) {
        (true, Some(sol)) => Ok(sol.t_max_k - 273.15),
        _ => Err(state.status_toast.clone()),
    }
}

/// `"{what} → peak 71.2°C"`, or the failure instead of a made-up temperature.
fn reply_with_peak(state: &mut AppState, what: String) -> String {
    let lang = state.lang;
    match solve_for_reply(state) {
        Ok(t) => format!("{what} → {} {t:.1}°C", lang.pick("최고 온도", "peak")),
        Err(e) => format!("{what} — {e}"),
    }
}

/// Deterministic offline/// Deterministic offline Ko/En command parser translating everyday requests into real solver actions.
pub fn execute_assistant_command(state: &mut AppState, raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return state
            .lang
            .pick("명령을 입력해 주세요.", "Please enter a command.")
            .into();
    }
    let low = trimmed.to_ascii_lowercase();
    let is_ko = state.lang == Lang::Ko;

    let numbers = extract_numbers(&low);

    // 0. Ambient (`외기 40도`), before the target rule: "외기 온도 40도로 낮춰" is not a goal.
    let is_ambient = ["외기", "실내", "주변", "ambient"]
        .iter()
        .any(|w| low.contains(w));
    if is_ambient && !numbers.is_empty() {
        if numbers.len() > 1 {
            return state
                .lang
                .pick(
                    "외기 온도와 다른 조건은 한 번에 하나씩 입력해 주세요 (예: '외기 40도').",
                    "Please set the ambient on its own (e.g. 'ambient 40').",
                )
                .into();
        }
        let below_zero = low.contains("영하") || low.contains("minus");
        let amb = if below_zero {
            -numbers[0].abs()
        } else {
            numbers[0]
        }
        .clamp(-40.0, 200.0);
        state.push_undo_snapshot();
        state.scene_3d.t_ambient_k = amb + 273.15;
        let what = match state.lang {
            Lang::Ko => format!("외기 온도를 {amb:.1}°C로 변경"),
            Lang::En => format!("Set ambient temperature to {amb:.1}°C"),
        };
        return reply_with_peak(state, what);
    }

    // 1. Target temperature / auto-tune (`65도로 맞춰줘`, `tune to 70C`)
    if (low.contains("맞춰")
        || low.contains("이하")
        || low.contains("목표")
        || low.contains("낮춰")
        || low.contains("tune")
        || low.contains("target"))
        && (low.contains("도") || low.contains("°c") || low.contains(" c") || low.ends_with('c'))
    {
        if let Some(&val) = numbers.first() {
            let clamped = val.clamp(35.0, 1200.0);
            state.target_temp_goal_c = clamped;
            state.scene_3d.criteria.target_max_temp_c = Some(clamped);
            state.run_goal_driven_autotune();
            return if is_ko {
                format!("목표 {clamped:.0}°C 자동 냉각 탐색을 시작했습니다. 후보가 곧 [3. 결과·해결] 탭에 표시됩니다.")
            } else {
                format!(
                    "Searching designs for {clamped:.0}°C — candidates appear in the Results tab."
                )
            };
        }
    }

    // 2. Material swap what-if (`구리로 바꿔줘`, `aluminum`, `히트파이프`)
    let target_mat = if low.contains("구리") || low.contains("copper") {
        Some(SolidMaterialId::CopperC10200)
    } else if low.contains("알루미늄") || low.contains("aluminum") {
        Some(SolidMaterialId::Aluminum6063)
    } else if low.contains("히트파이프") || low.contains("heatpipe") {
        Some(SolidMaterialId::CopperHeatPipe)
    } else if low.contains("플라스틱") || low.contains("abs") || low.contains("plastic") {
        Some(SolidMaterialId::AbsPlastic)
    } else {
        None
    };
    if let Some(new_mat) = target_mat {
        if low.contains("바꿔")
            || low.contains("변경")
            || low.contains("교체")
            || low.contains("비교")
            || low.contains("swap")
            || low.contains("change")
            || low.contains("switch")
        {
            let before_c = state.solution_3d.as_ref().map(|s| s.t_max_k - 273.15);
            state.push_undo_snapshot();
            let mut count = 0usize;
            for b in &mut state.scene_3d.bodies {
                let n = b.name.to_ascii_lowercase();
                if n.contains("heatsink")
                    || n.contains("fin")
                    || n.contains("base")
                    || n.contains("spreader")
                    || n.contains("block")
                    || n.contains("enclosure")
                    || n.contains("rib")
                {
                    b.material = new_mat;
                    b.custom_material = None;
                    count += 1;
                }
            }
            if count == 0 {
                if let Some(first) = state.scene_3d.bodies.last_mut() {
                    first.material = new_mat;
                    first.custom_material = None;
                    count = 1;
                }
            }
            if state.is_parametric_heatsink() {
                state.heatsink_params.material = new_mat;
            }
            let after_c = solve_for_reply(state);
            let mat_name = new_mat.display_name(is_ko);
            return match (before_c, after_c) {
                (Some(b), Ok(a)) => {
                    if is_ko {
                        format!(
                            "방열/구조 부품 {count}개를 '{mat_name}'(으)로 변경: 최고 온도 {b:.1}°C → {a:.1}°C (ΔT = {:+.1}°C)",
                            a - b
                        )
                    } else {
                        format!(
                            "Swapped {count} body(ies) to {mat_name}: peak {b:.1}°C → {a:.1}°C (ΔT = {:+.1}°C)",
                            a - b
                        )
                    }
                }
                (None, Ok(a)) if is_ko => {
                    format!("부품 {count}개를 '{mat_name}'(으)로 변경 → 최고 온도 {a:.1}°C")
                }
                (None, Ok(a)) => format!("Swapped {count} body(ies) to {mat_name} → peak {a:.1}°C"),
                (_, Err(e)) => e,
            };
        }
    }

    // 3. Quiet / silent / fanless
    if low.contains("조용")
        || low.contains("무팬")
        || low.contains("무소음")
        || low.contains("quiet")
        || low.contains("silent")
        || low.contains("fanless")
    {
        state.push_undo_snapshot();
        let preset = if low.contains("무팬") || low.contains("무소음") || low.contains("fanless")
        {
            CoolingEnvironmentPreset::NaturalStillAir
        } else {
            CoolingEnvironmentPreset::QuietFan
        };
        state.cooling_preset = preset;
        state.scene_3d.h_conv_w_m2_k = preset.effective_h();
        let what = match state.lang {
            Lang::Ko => format!(
                "{} 조건(h={:.1}) 적용",
                preset.label(state.lang),
                preset.effective_h()
            ),
            Lang::En => format!(
                "Applied {} (h={:.1})",
                preset.label(state.lang),
                preset.effective_h()
            ),
        };
        return reply_with_peak(state, what);
    }

    // 4. Liquid / blower cooling
    if low.contains("수냉") || low.contains("liquid") || low.contains("water") {
        state.push_undo_snapshot();
        state.cooling_preset = CoolingEnvironmentPreset::LiquidWaterJacket;
        state.scene_3d.h_conv_w_m2_k = CoolingEnvironmentPreset::LiquidWaterJacket.effective_h();
        let what = state
            .lang
            .pick("수냉 워터블록 조건 적용", "Switched to liquid cooling")
            .into();
        return reply_with_peak(state, what);
    }
    if low.contains("블로워")
        || low.contains("강력")
        || low.contains("blower")
        || low.contains("server")
    {
        state.push_undo_snapshot();
        state.cooling_preset = CoolingEnvironmentPreset::HighSpeedServerFan;
        state.scene_3d.h_conv_w_m2_k = CoolingEnvironmentPreset::HighSpeedServerFan.effective_h();
        let what = state
            .lang
            .pick("고속 블로워 조건 적용", "Switched to high-speed blower")
            .into();
        return reply_with_peak(state, what);
    }

    // 5. Hotspot diagnosis ("왜 뜨거워?", "why hot")
    if low.contains("왜")
        || low.contains("원인")
        || low.contains("진단")
        || low.contains("뜨거")
        || low.contains("why")
        || low.contains("hot")
    {
        if let Some(ref sol) = state.solution_3d {
            let d = build_plain_language_diagnosis(&state.scene_3d, sol, state.prev_t_max_c);
            return if is_ko {
                format!(
                    "{} | 추천: {}",
                    d.headline_ko,
                    d.actions_ko.first().map(String::as_str).unwrap_or("")
                )
            } else {
                format!(
                    "{} | Tip: {}",
                    d.headline_en,
                    d.actions_en.first().map(String::as_str).unwrap_or("")
                )
            };
        }
    }

    // 6. Power update (`100W`)
    if low.contains('w')
        && (low.contains("발열")
            || low.contains("전력")
            || low.contains("올려")
            || low.contains("power")
            || low.ends_with('w'))
    {
        if let Some(&q) = numbers.first() {
            let q = q.clamp(1.0, 2000.0);
            let old: f64 = state.scene_3d.bodies.iter().map(|b| b.heat_power_w).sum();
            if old <= 0.0 {
                return state
                    .lang
                    .pick(
                        "발열 부품이 없습니다. [2. 열·냉각] 탭에서 발열 부품을 먼저 지정해 주세요.",
                        "No part has a heat load yet. Set one in the Heat/Cool tab first.",
                    )
                    .into();
            }
            state.push_undo_snapshot();
            // Several sources (battery cells, multi-chip boards) keep their proportions.
            for b in &mut state.scene_3d.bodies {
                b.heat_power_w *= q / old;
            }
            if state.is_parametric_heatsink() {
                state.heatsink_params.heat_load_w = q;
            }
            let what = match state.lang {
                Lang::Ko => format!("총 발열량을 {q:.1}W로 변경"),
                Lang::En => format!("Set the total heat load to {q:.1} W"),
            };
            return reply_with_peak(state, what);
        }
    }

    // 7. Preset / view switching
    if low.contains("충전기") || low.contains("charger") {
        state.select_3d_preset(ThermalPreset3D::SealedChargerAdapter);
        return if is_ko {
            "밀폐형 GaN 충전기 프리셋으로 전환했습니다.".into()
        } else {
            "Loaded Sealed GaN Charger preset.".into()
        };
    }
    if low.contains("led") || low.contains("조명") {
        state.select_3d_preset(ThermalPreset3D::HighPowerLedLamp);
        return if is_ko {
            "고출력 LED 방열판 프리셋으로 전환했습니다.".into()
        } else {
            "Loaded High-Power LED preset.".into()
        };
    }
    if low.contains("노트북") || low.contains("laptop") {
        state.select_3d_preset(ThermalPreset3D::LaptopHeatpipeCooler);
        return if is_ko {
            "노트북 히트파이프 쿨러 프리셋으로 전환했습니다.".into()
        } else {
            "Loaded Laptop Heat-Pipe preset.".into()
        };
    }
    if low.contains("모터") || low.contains("제어함") || low.contains("motor") {
        state.select_3d_preset(ThermalPreset3D::MotorDriverEnclosure);
        return if is_ko {
            "모터 드라이버 제어함 프리셋으로 전환했습니다.".into()
        } else {
            "Loaded Motor Driver Enclosure preset.".into()
        };
    }
    if low.contains("xray") || low.contains("x-ray") || low.contains("투시") {
        state.xray_mode = !state.xray_mode;
        return if is_ko {
            format!(
                "X-Ray 투시 모드를 {}습니다.",
                if state.xray_mode { "켰" } else { "껐" }
            )
        } else {
            format!(
                "Toggled X-Ray mode {}.",
                if state.xray_mode { "ON" } else { "OFF" }
            )
        };
    }

    if is_ko {
        "예시 명령: '65도로 맞춰줘', '구리로 바꿔줘', '조용한 팬', '왜 뜨거워?', '발열 100W', '외기 40도', '충전기 열어줘'".into()
    } else {
        "Try: 'tune to 65C', 'swap to copper', 'quiet fan', 'why hot?', 'power 100W', 'ambient 40', 'charger'".into()
    }
}

/// Renders the compact inline offline command assistant bar at the bottom of the 3D CentralPanel.
pub fn draw_assistant_bar(ui: &mut Ui, state: &mut AppState, lang: Lang) {
    if !state.assistant_open {
        return;
    }
    egui::Frame::NONE
        .fill(Color32::from_rgb(14, 22, 36))
        .stroke(Stroke::new(1.0, Color32::from_rgb(56, 130, 198)))
        .corner_radius(egui::CornerRadius::same(8))
        .inner_margin(egui::Margin::symmetric(10, 6))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(lang.pick("⚡ 설계 도우미", "⚡ Assistant"))
                        .size(11.5)
                        .strong()
                        .color(Color32::from_rgb(125, 211, 252)),
                );
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut state.assistant_input)
                        .hint_text(lang.pick(
                            "예: 65도로 맞춰줘 / 구리로 바꿔줘 / 왜 뜨거워?",
                            "e.g. tune to 65C / swap to copper / why hot?",
                        ))
                        .desired_width((ui.available_width() - 108.0).max(120.0)),
                );
                let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                let run_clicked = ui
                    .button(RichText::new(lang.pick("실행", "Run")).size(11.0).strong())
                    .clicked();
                if enter || run_clicked {
                    let cmd = state.assistant_input.clone();
                    state.assistant_input.clear();
                    let reply = execute_assistant_command(state, &cmd);
                    state.assistant_history.push(AssistantMessage {
                        is_user: true,
                        text: cmd,
                    });
                    state.assistant_history.push(AssistantMessage {
                        is_user: false,
                        text: reply.clone(),
                    });
                    if state.assistant_history.len() > 8 {
                        let drop_n = state.assistant_history.len() - 8;
                        state.assistant_history.drain(0..drop_n);
                    }
                    state.status_toast = reply;
                }
                if ui.small_button("×").clicked() {
                    state.assistant_open = false;
                }
            });

            // 4 Quick chips
            ui.horizontal_wrapped(|ui| {
                for chip in [
                    lang.pick("65도로 맞춰줘", "tune to 65C"),
                    lang.pick("구리로 바꿔줘", "swap to copper"),
                    lang.pick("왜 뜨거워?", "why hot?"),
                    lang.pick("조용한 팬", "quiet fan"),
                ] {
                    if ui.small_button(chip).clicked() {
                        let reply = execute_assistant_command(state, chip);
                        state.assistant_history.push(AssistantMessage {
                            is_user: true,
                            text: chip.to_string(),
                        });
                        state.assistant_history.push(AssistantMessage {
                            is_user: false,
                            text: reply.clone(),
                        });
                        if state.assistant_history.len() > 8 {
                            let drop_n = state.assistant_history.len() - 8;
                            state.assistant_history.drain(0..drop_n);
                        }
                        state.status_toast = reply;
                    }
                }
            });

            // Latest 2 replies
            let start = state.assistant_history.len().saturating_sub(2);
            for msg in &state.assistant_history[start..] {
                let (prefix, col) = if msg.is_user {
                    ("› ", Color32::from_rgb(148, 163, 184))
                } else {
                    ("● ", Color32::from_rgb(110, 231, 183))
                };
                ui.label(
                    RichText::new(format!("{prefix}{}", msg.text))
                        .size(10.8)
                        .color(col),
                );
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_mass_and_cost_are_positive_and_copper_exceeds_aluminum() {
        let mut al = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        al.grid_resolution = 16;
        let (m_al, c_al) = compute_scene_mass_and_cost(&al);
        assert!(m_al > 10.0);
        assert!(c_al > 0.0);

        let mut cu = al.clone();
        for b in &mut cu.bodies {
            if b.name.to_ascii_lowercase().contains("heatsink") {
                b.material = SolidMaterialId::CopperC10200;
            }
        }
        let (m_cu, c_cu) = compute_scene_mass_and_cost(&cu);
        assert!(m_cu > m_al);
        assert!(c_cu > c_al);
    }

    #[test]
    fn assistant_parses_material_quiet_hotspot_and_fallback() {
        let mut state = AppState::default();
        state.scene_3d.grid_resolution = 16;

        let r_mat = execute_assistant_command(&mut state, "구리로 바꿔줘");
        assert!(r_mat.contains("ΔT"));

        let r_quiet = execute_assistant_command(&mut state, "조용한 팬");
        assert_eq!(state.cooling_preset, CoolingEnvironmentPreset::QuietFan);
        assert!(r_quiet.contains("°C"));

        let r_why = execute_assistant_command(&mut state, "왜 뜨거워?");
        assert!(!r_why.is_empty());

        let r_fb = execute_assistant_command(&mut state, "알 수 없는 말");
        assert!(r_fb.contains("예시 명령"));
    }

    #[test]
    fn mass_of_an_imported_part_comes_from_its_mesh() {
        let mut sc = ThermalScene3D::from_preset(ThermalPreset3D::InsulatedSteamPipe);
        let (exact, _) = compute_scene_mass_and_cost(&sc);
        for b in &mut sc.bodies {
            b.shape = VolumeShape::CustomMesh;
        }
        let (from_mesh, _) = compute_scene_mass_and_cost(&sc);
        // Facetted cylinders are slightly smaller than round ones.
        assert!(
            (from_mesh / exact - 1.0).abs() < 0.05,
            "{from_mesh} g vs {exact} g"
        );
        let mut open = sc.bodies[0].mesh.clone();
        assert!(mesh_volume_m3(&open).1);
        open.indices.truncate(open.indices.len() / 2);
        assert!(!mesh_volume_m3(&open).1);
    }

    #[test]
    fn numbers_in_commands_keep_sign_and_grouping() {
        assert_eq!(extract_numbers("외기 -10도"), [-10.0]);
        assert_eq!(extract_numbers("65-70도"), [65.0, 70.0]);
        assert_eq!(extract_numbers("발열 1,200w"), [1200.0]);
        assert_eq!(extract_numbers("3,5 and 2.5."), [3.0, 5.0, 2.5]);
        assert!(extract_numbers("구리").is_empty());
    }

    #[test]
    fn ambient_commands_change_the_ambient_not_the_goal() {
        let mut st = AppState::default();
        let goal = st.target_temp_goal_c;
        execute_assistant_command(&mut st, "외기 온도 10도로 낮춰");
        assert!((st.scene_3d.t_ambient_k - 283.15).abs() < 1e-9);
        assert_eq!(st.target_temp_goal_c, goal);
        execute_assistant_command(&mut st, "외기 영하 10도");
        assert!((st.scene_3d.t_ambient_k - 263.15).abs() < 1e-9);
    }

    #[test]
    fn power_command_sets_the_total_and_keeps_proportions() {
        let mut st = AppState::default();
        st.scene_3d = ThermalScene3D::from_preset(ThermalPreset3D::BatteryPackCooling);
        let loads = |st: &AppState| -> Vec<f64> {
            st.scene_3d.bodies.iter().map(|b| b.heat_power_w).collect()
        };
        let before = loads(&st);
        assert!(before.iter().filter(|q| **q > 0.0).count() > 1);
        let k = 100.0 / before.iter().sum::<f64>();
        execute_assistant_command(&mut st, "발열 100W");
        for (new, old) in loads(&st).iter().zip(&before) {
            assert!((new - k * old).abs() < 1e-9);
        }
    }

    #[test]
    fn a_failed_solve_is_reported_instead_of_zero_degrees() {
        let mut st = AppState::default();
        st.scene_3d.bodies.clear();
        let reply = execute_assistant_command(&mut st, "조용한 팬");
        assert!(!reply.contains("0.0°C"), "{reply}");
    }

    #[test]
    fn snapshots_have_unique_slots_and_restore_the_whole_model() {
        let mut st = AppState::default();
        capture_design_snapshot(&mut st);
        capture_design_snapshot(&mut st);
        st.design_snapshots.remove(0);
        capture_design_snapshot(&mut st);
        let mut slots: Vec<usize> = st.design_snapshots.iter().map(|s| s.slot).collect();
        slots.sort();
        assert_eq!(slots, [0, 1]);

        // Nothing is stored while the result on screen belongs to other inputs.
        st.scene_3d.t_ambient_k += 5.0;
        capture_design_snapshot(&mut st);
        assert_eq!(st.design_snapshots.len(), 2);

        let snap = st.design_snapshots[0].state.clone();
        st.replace_scene(
            ThermalScene3D::from_preset(ThermalPreset3D::BatteryPackCooling),
            Some(ThermalPreset3D::BatteryPackCooling),
        );
        st.restore_snapshot(snap);
        assert!(st.is_parametric_heatsink());
    }

    #[test]
    fn cad_wizard_keeps_small_loads_and_moves_the_assumed_source() {
        let mut sc = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        sc.bodies[0].heat_power_w = 5.0;
        sc.bodies[2].custom_material = Some(SolidMaterial::preset(SolidMaterialId::AbsPlastic));
        sc.h_conv_w_m2_k = 41.0;
        let mut wiz = CadImportWizardState::from_scene(&sc);
        assert_eq!(wiz.heat_power_w, 5.0);
        wiz.heat_body_idx = 2;
        wiz.heat_material = SolidMaterialId::CopperC10200;
        wiz.apply_to(&mut sc);
        assert_eq!(sc.bodies[0].heat_power_w, 0.0);
        assert_eq!(sc.bodies[2].heat_power_w, 5.0);
        assert!(sc.bodies[2].effective_material().k_300_w_m_k > 300.0);
        assert_eq!(sc.h_conv_w_m2_k, 41.0);
    }
}
