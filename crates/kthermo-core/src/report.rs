//! Engineering Report Exporters (UTF-8 BOM CSV + Self-Contained Print-Ready HTML Report with SVG Charts).

use std::fmt::Write as _;
use std::path::Path;

use crate::mesh3d::{FaceBoundaryKind, ThermalScene3D};
use crate::solver3d::ThermalSolution3D;

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

/// Quotes a CSV field and defuses spreadsheet formulas: part names come from imported CAD files,
/// and Excel executes cells that start with `=`, `@`, `+` or `-`.
pub(crate) fn escape_csv(s: &str) -> String {
    let formula = match s.chars().next() {
        Some('=' | '@' | '\t' | '\r') => true,
        // Signed measurements ("-5.0 °C") are harmless and stay untouched
        Some('+' | '-') => s[1..].contains(['=', '@', '+', '-', '*', '(', '|', '!']),
        _ => false,
    };
    let s = if formula {
        format!("'{s}")
    } else {
        s.to_string()
    };
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s
    }
}

/// Traffic-light verdict level for non-expert decision summaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlainVerdictLevel {
    Safe,
    Caution,
    Danger,
}

impl PlainVerdictLevel {
    pub fn label_ko(self) -> &'static str {
        match self {
            Self::Safe => "안전 · 통과",
            Self::Caution => "주의 · 여유 부족",
            Self::Danger => "위험 · 개선 필요",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::Safe => "SAFE / PASS",
            Self::Caution => "CAUTION / LOW MARGIN",
            Self::Danger => "DANGER / ACTION NEEDED",
        }
    }
}

/// Plain-language diagnosis translating thermal/CFD/stress metrics into practical guidance.
#[derive(Clone, Debug)]
pub struct PlainLanguageDiagnosis {
    pub level: PlainVerdictLevel,
    pub headline_ko: String,
    pub headline_en: String,
    pub touch_safety_ko: String,
    pub touch_safety_en: String,
    pub cooling_noise_ko: String,
    pub cooling_noise_en: String,
    pub headroom_ko: String,
    pub headroom_en: String,
    pub before_after_ko: Option<String>,
    pub before_after_en: Option<String>,
    pub actions_ko: Vec<String>,
    pub actions_en: Vec<String>,
}

/// Builds a human-readable, traffic-light diagnosis for both non-experts and approval reports.
pub fn build_plain_language_diagnosis(
    scene: &ThermalScene3D,
    sol: &ThermalSolution3D,
    baseline_tmax_c: Option<f64>,
) -> PlainLanguageDiagnosis {
    let t_max_c = sol.t_max_k - 273.15;
    let t_amb_c = scene.t_ambient_k - 273.15;

    let hottest = sol
        .body_summaries
        .iter()
        .max_by(|a, b| a.t_max_k.total_cmp(&b.t_max_k));
    let worst_margin_body = sol
        .body_summaries
        .iter()
        .min_by(|a, b| (a.max_service_t_k - a.t_max_k).total_cmp(&(b.max_service_t_k - b.t_max_k)));
    let has_overtemp = sol
        .body_summaries
        .iter()
        .any(|b| b.t_max_k > b.max_service_t_k)
        || scene
            .criteria
            .target_max_temp_c
            .is_some_and(|tgt| t_max_c > tgt);
    let has_overstress = sol
        .body_summaries
        .iter()
        .any(|b| b.max_thermal_stress_mpa > b.yield_mpa);
    let min_margin_c = sol.spec_audit.min_temp_margin_c;

    let level = if has_overtemp
        || has_overstress
        || matches!(sol.spec_audit.overall, crate::solver3d::AuditVerdict::Fail)
    {
        PlainVerdictLevel::Danger
    } else if min_margin_c < 10.0
        || matches!(
            sol.spec_audit.overall,
            crate::solver3d::AuditVerdict::Marginal
        )
    {
        PlainVerdictLevel::Caution
    } else {
        PlainVerdictLevel::Safe
    };

    let hottest_name = hottest.map(|b| b.name.as_str()).unwrap_or("핵심 부품");
    let hottest_name_en = hottest.map(|b| b.name.as_str()).unwrap_or("Hotspot body");

    // The part to talk about is the one closest to (or beyond) *its own* limit, which need not be
    // the hottest one; the user's target applies to the hottest part.
    let mut critical = worst_margin_body.map(|b| {
        (
            b.name.as_str(),
            b.t_max_k - 273.15,
            b.max_service_t_k - 273.15,
        )
    });
    if let Some(tgt) = scene.criteria.target_max_temp_c {
        if critical.is_none_or(|(_, t, lim)| tgt - t_max_c < lim - t) {
            critical = Some((hottest_name, t_max_c, tgt));
        }
    }
    let (crit_name, crit_t_c, limit_c) = critical.unwrap_or((hottest_name, t_max_c, 100.0));
    let overstressed = sol
        .body_summaries
        .iter()
        .filter(|b| b.max_thermal_stress_mpa > b.yield_mpa)
        .max_by(|a, b| {
            let ratio = |s: &crate::solver3d::BodyThermalSummary| {
                s.max_thermal_stress_mpa / s.yield_mpa.max(1e-9)
            };
            ratio(a).total_cmp(&ratio(b))
        })
        .filter(|_| !has_overtemp);
    let (excess_ko, excess_en) = match overstressed {
        Some(b) => (
            format!(
                "'{}'(열응력 {:.0} MPa, 항복강도 {:.0} MPa)",
                b.name, b.max_thermal_stress_mpa, b.yield_mpa
            ),
            format!(
                "'{}' ({:.0} MPa vs {:.0} MPa yield)",
                b.name, b.max_thermal_stress_mpa, b.yield_mpa
            ),
        ),
        None => (
            format!("'{crit_name}'({crit_t_c:.1}°C, 허용 {limit_c:.0}°C)"),
            format!("'{crit_name}' ({crit_t_c:.1} C vs {limit_c:.0} C limit)"),
        ),
    };

    let (headline_ko, headline_en) = match level {
        PlainVerdictLevel::Safe => (
            format!(
                "안심하고 사용할 수 있는 설계입니다. 가장 뜨거운 '{hottest_name}' 부품이 {t_max_c:.1}°C로 여유({min_margin_c:+.1}°C)가 충분합니다."
            ),
            format!(
                "Safe design. Peak part '{hottest_name_en}' reaches {t_max_c:.1} C with healthy margin ({min_margin_c:+.1} C)."
            ),
        ),
        PlainVerdictLevel::Caution => (
            format!(
                "사용 가능하나 여유가 빠듯합니다. '{crit_name}'({crit_t_c:.1}°C)가 한계에 가까워 여름철·고부하 조건 확인을 권장합니다."
            ),
            format!(
                "Acceptable but tight margin. '{crit_name}' ({crit_t_c:.1} C) sits near limit; check worst-case ambient."
            ),
        ),
        PlainVerdictLevel::Danger => (
            format!(
                "열 또는 응력 한계를 초과했습니다! {excess_ko}의 냉각·재질 개선이 필요합니다."
            ),
            format!(
                "Thermal/stress limit exceeded! {excess_en} needs cooling or material upgrade."
            ),
        ),
    };

    // Touch safety estimate based on outer/case/enclosure body or peak temperature for low-temp products
    let case_body = sol
        .body_summaries
        .iter()
        .find(|b| {
            let n = b.name.to_ascii_lowercase();
            n.contains("case")
                || n.contains("enclosure")
                || n.contains("shell")
                || n.contains("lid")
                || n.contains("cover")
                || n.contains("rib")
                || n.contains("fin")
        })
        .or(hottest);
    let touch_c = case_body.map(|b| b.t_max_k - 273.15).unwrap_or(t_max_c);
    let touch_part_name = case_body.map(|b| b.name.as_str()).unwrap_or("외장");
    let (touch_safety_ko, touch_safety_en) = if touch_c < 45.0 {
        (
            format!("손으로 만져도 안전한 온도입니다 ({touch_part_name} 최고 {touch_c:.1}°C)"),
            format!("Safe to touch ({touch_part_name} peak {touch_c:.1} C < 45 C)"),
        )
    } else if touch_c < 60.0 {
        (
            format!("따뜻하거나 뜨겁게 느껴질 수 있습니다 ({touch_part_name} {touch_c:.1}°C, 장시간 접촉 주의)"),
            format!("Warm/hot surface ({touch_part_name} {touch_c:.1} C; avoid prolonged contact)"),
        )
    } else if touch_c < 85.0 {
        (
            format!("저온 화상 주의 구간입니다 ({touch_part_name} {touch_c:.1}°C, 단열·보호 커버 권장)"),
            format!("Burn caution surface ({touch_part_name} {touch_c:.1} C; guard or insulation advised)"),
        )
    } else {
        (
            format!("고온 화상 위험! ({touch_part_name} {touch_c:.1}°C — 직접 접촉 금지 및 경고 표기 필수)"),
            format!("High burn hazard ({touch_part_name} {touch_c:.1} C; shield required)"),
        )
    };

    // Fan / noise suitability from h_conv or CFD pumping power
    let h = scene.h_conv_w_m2_k;
    let (cooling_noise_ko, cooling_noise_en) = if let Some(ref cfd) = sol.cfd_result {
        if cfd.pressure_drop_pa < 20.0 {
            (
                format!(
                    "저소음 유로 조건 (압력강하 {:.1} Pa, 송풍 동력 {:.3} W)",
                    cfd.pressure_drop_pa, cfd.pumping_power_w
                ),
                format!(
                    "Quiet airflow path (dP {:.1} Pa, pumping {:.3} W)",
                    cfd.pressure_drop_pa, cfd.pumping_power_w
                ),
            )
        } else if cfd.pressure_drop_pa < 100.0 {
            (
                format!(
                    "표준 팬 필요 (압력강하 {:.1} Pa, 중저소음 팬 적합)",
                    cfd.pressure_drop_pa
                ),
                format!(
                    "Standard fan required (dP {:.1} Pa, moderate noise)",
                    cfd.pressure_drop_pa
                ),
            )
        } else {
            (
                format!(
                    "고풍압·고소음 팬 또는 수냉 검토 (압력강하 {:.1} Pa)",
                    cfd.pressure_drop_pa
                ),
                format!(
                    "High-static fan or liquid cooling advised (dP {:.1} Pa)",
                    cfd.pressure_drop_pa
                ),
            )
        }
    } else if h <= 16.0 {
        (
            format!("무팬 자연냉각 가능 구간 (대류계수 h = {h:.0}, 무소음 · 0 dBA)"),
            format!("Fanless natural convection (h={h:.0} W/m2K, silent 0 dBA)"),
        )
    } else if h <= 45.0 {
        (
            format!("저소음 대형 팬 권장 (h = {h:.0}, 생활 소음 수준)"),
            format!("Quiet low-RPM fan regime (h={h:.0} W/m2K)"),
        )
    } else if h <= 120.0 {
        (
            format!("강제 공랭 팬 필요 (h = {h:.0}, 중·고풍량 소음 예상)"),
            format!("Forced-air fan regime (h={h:.0} W/m2K, audible airflow)"),
        )
    } else {
        (
            format!("고속 블로워·수냉·고속 유동 구간 (h = {h:.0})"),
            format!("High-velocity/liquid cooling regime (h={h:.0} W/m2K)"),
        )
    };

    // Power headroom estimate
    let (headroom_ko, headroom_en) = if let Some(ref jm) = sol.jedec_metrics {
        let pct = jm.power_headroom_pct;
        if pct >= 0.0 {
            (
                format!(
                    "현재 발열 대비 최대 {:.1} W까지 여유 (+{pct:.0}% 수용 가능)",
                    jm.p_max_at_ambient_w
                ),
                format!(
                    "Max safe power ~{:.1} W ({pct:+.0}% headroom at {:.0} C amb)",
                    jm.p_max_at_ambient_w, t_amb_c
                ),
            )
        } else {
            (
                format!(
                    "허용 전력({:.1} W)을 초과했습니다 ({pct:+.0}% 부족)",
                    jm.p_max_at_ambient_w
                ),
                format!(
                    "Exceeds safe power ({:.1} W max, {pct:+.0}% deficit)",
                    jm.p_max_at_ambient_w
                ),
            )
        }
    } else if sol.total_heat_in_w > 1e-6 && (t_max_c - t_amb_c) > 0.5 {
        // Temperature rises scale with power: the first part to reach its limit decides
        let (target_c, scale) = match scene.criteria.target_max_temp_c {
            Some(tgt) => (tgt, (tgt - t_amb_c) / (t_max_c - t_amb_c)),
            None => sol
                .body_summaries
                .iter()
                .map(|b| (b.t_max_k - 273.15, b.max_service_t_k - 273.15))
                .filter(|(t, _)| t - t_amb_c > 0.5)
                .map(|(t, lim)| (lim, (lim - t_amb_c) / (t - t_amb_c)))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap_or((limit_c, (limit_c - t_amb_c) / (t_max_c - t_amb_c))),
        };
        let max_q = sol.total_heat_in_w * scale.max(0.0);
        let pct = (max_q - sol.total_heat_in_w) / sol.total_heat_in_w * 100.0;
        if pct >= 0.0 {
            (
                format!("목표({target_c:.0}°C) 기준 최대 약 {max_q:.1} W까지 버틸 수 있습니다 (+{pct:.0}%)"),
                format!("Estimated max load ~{max_q:.1} W for {target_c:.0} C target ({pct:+.0}%)"),
            )
        } else {
            (
                format!("목표({target_c:.0}°C) 유지를 위해 발열을 약 {max_q:.1} W 이하로 줄여야 합니다 ({pct:+.0}%)"),
                format!("Reduce load below ~{max_q:.1} W to stay under {target_c:.0} C ({pct:+.0}%)"),
            )
        }
    } else {
        (
            format!("외기 {t_amb_c:.1}°C 기준 안정 온도 범위 (최고 {t_max_c:.1}°C)"),
            format!("Steady thermal profile at {t_amb_c:.1} C ambient (peak {t_max_c:.1} C)"),
        )
    };

    let (before_after_ko, before_after_en) = if let Some(base) = baseline_tmax_c {
        let dt = t_max_c - base;
        if dt.abs() >= 0.05 {
            (
                Some(format!("이전 안({base:.1}°C) 대비 {dt:+.1}°C 변화")),
                Some(format!("Delta vs previous ({base:.1} C): {dt:+.1} C")),
            )
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    // Top 3 actionable plain-language recommendations
    let mut actions_ko = Vec::new();
    let mut actions_en = Vec::new();
    match level {
        PlainVerdictLevel::Danger | PlainVerdictLevel::Caution => {
            if h < 45.0 {
                actions_ko.push(
                    "통풍구를 넓히거나 저소음 팬을 추가해 공기 흐름(대류)을 강화하세요.".into(),
                );
                actions_en.push(
                    "Increase airflow or add a quiet fan to raise convective cooling.".into(),
                );
            } else {
                actions_ko.push(
                    "방열 핀 높이를 키우거나 수냉 플레이트·히트파이프 구조를 검토하세요.".into(),
                );
                actions_en.push(
                    "Increase fin surface area or adopt heat-pipes / liquid cold-plate.".into(),
                );
            }
            if t_max_c > 250.0 {
                actions_ko.push("초내열합금·세라믹 열차폐 코팅(TBC) 보강 또는 내부 냉각 유로 온도 저감을 검토하세요.".into());
                actions_en.push(
                    "Consider thicker ceramic TBC coating, superalloy upgrade, or cooler internal bleed air."
                        .into(),
                );
            } else if scene.default_contact_resistance_m2_k_w > 3.0e-5 {
                actions_ko.push(
                    "접합면 서멀 구리스/패드(TIM)를 고전도 제품으로 교체해 접촉열저항을 줄이세요."
                        .into(),
                );
                actions_en
                    .push("Upgrade TIM pad/grease to lower interfacial contact resistance.".into());
            } else {
                actions_ko.push("방열판·외함 재질을 알루미늄 → 구리 또는 히트파이프로 변경해 열 확산을 높이세요.".into());
                actions_en.push(
                    "Switch spreader/heatsink material from Aluminum to Copper or Heat-Pipe."
                        .into(),
                );
            }
            if !scene.enable_radiation && h <= 25.0 {
                actions_ko.push("무팬/저풍속 제품이라면 복사 방열(표면 산화피막·어두운 도장)을 켜서 추가 효과를 확인하세요.".into());
                actions_en.push(
                    "Enable surface radiation and dark anodizing for extra low-airflow cooling."
                        .into(),
                );
            } else if has_overstress {
                actions_ko.push("열응력이 항복강도를 넘었습니다. 팽창 여유(슬롯)를 두거나 저열팽창 재질을 선택하세요.".into());
                actions_en.push(
                    "Thermal stress exceeds yield. Add expansion compliance or lower-CTE material."
                        .into(),
                );
            } else {
                actions_ko.push("하단 '[⚡ 도우미]'에 '65도로 맞춰줘'처럼 입력하면 목표 온도에 맞는 냉각 조건을 자동 탐색합니다.".into());
                actions_en.push(
                    "Try Assistant command like 'tune to 70C' to auto-search cooling settings."
                        .into(),
                );
            }
        }
        PlainVerdictLevel::Safe => {
            actions_ko.push("현재 온도와 여유가 충분합니다. 원가 절감을 위해 구리→알루미늄 또는 저풍량 팬 비교를 권장합니다.".into());
            actions_en.push("Margin is ample. Consider lighter/cheaper Aluminum or lower fan RPM for cost/noise savings.".into());
            actions_ko.push("상단/하단 '[+ 비교안 저장]'을 눌러 소재·냉각 변경 전후의 온도·무게·비용을 비교해 보세요.".into());
            actions_en.push("Save a comparison snapshot to benchmark weight, cost, and temperature alternatives.".into());
            actions_ko.push("최종 검토 시 HTML 또는 PDF 보고서를 저장해 설계 리뷰·승인 문서로 바로 공유할 수 있습니다.".into());
            actions_en.push(
                "Export the HTML or PDF report to share an approval-ready decision summary.".into(),
            );
        }
    }

    PlainLanguageDiagnosis {
        level,
        headline_ko,
        headline_en,
        touch_safety_ko,
        touch_safety_en,
        cooling_noise_ko,
        cooling_noise_en,
        headroom_ko,
        headroom_en,
        before_after_ko,
        before_after_en,
        actions_ko,
        actions_en,
    }
}

/// Generates a UTF-8 CSV (with BOM for Korean Excel compatibility) covering:
/// 1. Global KPI & Energy Conservation summary
/// 2. Per-Body Thermal & Structural Stress summary
/// 3. Transient `T(t)` timeline table (if available)
/// 4. Conjugate CFD channel profile `x, T_fluid, h_local, u_ch, Re, dP` (if enabled)
pub fn generate_thermal_csv(scene: &ThermalScene3D, sol: &ThermalSolution3D) -> String {
    let mut out = String::from("\u{FEFF}");
    let _ = writeln!(out, "# KThermo 3D Thermal & Conjugate CFD Analysis CSV");
    let _ = writeln!(out, "Section,Key,Value,Unit");
    let _ = writeln!(out, "Summary,Title,{},", escape_csv(&scene.title));
    let _ = writeln!(
        out,
        "Summary,GridDims,{}x{}x{},voxels",
        sol.dims[0], sol.dims[1], sol.dims[2]
    );
    let _ = writeln!(out, "Summary,T_max,{:.3},C", sol.t_max_k - 273.15);
    let _ = writeln!(out, "Summary,T_mean,{:.3},C", sol.t_mean_k - 273.15);
    let _ = writeln!(out, "Summary,T_min,{:.3},C", sol.t_min_k - 273.15);
    let _ = writeln!(out, "Summary,T_ambient,{:.3},C", scene.t_ambient_k - 273.15);
    if let Some(rth) = sol.r_theta_ja_k_w {
        let _ = writeln!(out, "Summary,R_theta_ja,{:.4},K/W", rth);
    }
    let _ = writeln!(out, "Summary,Q_in_total,{:.4},W", sol.total_heat_in_w);
    let _ = writeln!(
        out,
        "Summary,Q_convection_out,{:.4},W",
        sol.q_convection_out_w
    );
    let _ = writeln!(
        out,
        "Summary,Q_radiation_out,{:.4},W",
        sol.q_radiation_out_w
    );
    let _ = writeln!(
        out,
        "Summary,Q_fixed_temperature_out,{:.4},W",
        sol.q_fixed_out_w
    );
    let _ = writeln!(
        out,
        "Summary,EnergyBalanceRelErr,{:.6},%",
        sol.energy_balance_rel_err * 100.0
    );
    let _ = writeln!(
        out,
        "Summary,MaxThermalStress,{:.3},MPa",
        sol.max_thermal_stress_mpa
    );
    let _ = writeln!(
        out,
        "Summary,DefaultContactResistance,{:e},m2*K/W",
        scene.default_contact_resistance_m2_k_w
    );
    if let Some(ref cfd) = sol.cfd_result {
        let _ = writeln!(out, "CFD,Fluid,{},", escape_csv(cfd.fluid.label_en()));
        let _ = writeln!(out, "CFD,T_inlet,{:.3},C", cfd.t_inlet_k - 273.15);
        let _ = writeln!(out, "CFD,T_outlet,{:.3},C", cfd.t_outlet_k - 273.15);
        let _ = writeln!(out, "CFD,Delta_T_fluid,{:.3},K", cfd.delta_t_fluid_k);
        let _ = writeln!(out, "CFD,PressureDrop,{:.3},Pa", cfd.pressure_drop_pa);
        let _ = writeln!(out, "CFD,PumpingPower,{:.4},W", cfd.pumping_power_w);
        let _ = writeln!(out, "CFD,Mean_h,{:.3},W/(m2*K)", cfd.mean_h_w_m2_k);
        let _ = writeln!(out, "CFD,Mean_Re,{:.1},-", cfd.mean_reynolds);
    }

    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "Body,Material,HeatPower_W,T_min_C,T_mean_C,T_max_C,MaxServiceT_C,MaxStress_MPa,Yield_MPa,Status"
    );
    for b in &sol.body_summaries {
        let status = if b.t_max_k > b.max_service_t_k || b.max_thermal_stress_mpa > b.yield_mpa {
            "WARNING"
        } else {
            "PASS"
        };
        let _ = writeln!(
            out,
            "{},{},{:.3},{:.3},{:.3},{:.3},{:.2},{:.3},{:.2},{}",
            escape_csv(&b.name),
            escape_csv(&b.material_en),
            b.heat_power_w,
            b.t_min_k - 273.15,
            b.t_mean_k - 273.15,
            b.t_max_k - 273.15,
            b.max_service_t_k - 273.15,
            b.max_thermal_stress_mpa,
            b.yield_mpa,
            status
        );
    }

    if !sol.transient_frames.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(out, "Transient_Time_s,T_min_C,T_mean_C,T_max_C");
        for f in &sol.transient_frames {
            let _ = writeln!(
                out,
                "{:.3},{:.3},{:.3},{:.3}",
                f.time_s,
                f.t_min_k - 273.15,
                f.t_mean_k - 273.15,
                f.t_max_k - 273.15
            );
        }
    }

    if let Some(ref cfd) = sol.cfd_result {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "CFD_x_mm,VoidFraction,Dh_mm,Velocity_m_s,Reynolds,Nusselt,h_local_W_m2K,T_fluid_C,Cumulative_dP_Pa"
        );
        for s in &cfd.slices {
            let _ = writeln!(
                out,
                "{:.3},{:.4},{:.3},{:.3},{:.1},{:.2},{:.2},{:.3},{:.3}",
                s.x_stream_m * 1e3,
                s.void_fraction,
                s.d_hydraulic_m * 1e3,
                s.velocity_m_s,
                s.reynolds,
                s.nusselt,
                s.h_local_w_m2_k,
                s.t_fluid_k - 273.15,
                s.cumulative_dp_pa
            );
        }
    }

    if !sol.probe_readings.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "Probe,Body,X_mm,Y_mm,Z_mm,Temp_C,HeatFlux_W_m2,ThermalStress_MPa"
        );
        for p in &sol.probe_readings {
            let _ = writeln!(
                out,
                "{},{},{:.2},{:.2},{:.2},{:.3},{:.1},{:.3}",
                escape_csv(&p.name),
                escape_csv(&p.body_name),
                p.pos_m[0] * 1e3,
                p.pos_m[1] * 1e3,
                p.pos_m[2] * 1e3,
                p.t_c,
                p.heat_flux_w_m2,
                p.thermal_stress_mpa
            );
        }
    }

    let _ = writeln!(out);
    let _ = writeln!(out, "AuditCheck,Measured,Requirement,Verdict");
    for chk in &sol.spec_audit.checks {
        let _ = writeln!(
            out,
            "{},{},{},{}",
            escape_csv(&chk.name_en),
            escape_csv(&chk.measured),
            escape_csv(&chk.requirement),
            chk.verdict.label_en()
        );
    }

    if let Some(ref jm) = sol.jedec_metrics {
        let _ = writeln!(out);
        let _ = writeln!(out, "JEDEC_Standard,Metric,Value,Unit");
        let _ = writeln!(
            out,
            "JESD51-1,SourceDie,{},",
            escape_csv(&jm.source_body_name)
        );
        let _ = writeln!(
            out,
            "JESD51-2A,Environment,{},",
            escape_csv(&jm.environment_std)
        );
        let _ = writeln!(
            out,
            "AEC-Q100,QualifiedGrade,{},",
            escape_csv(&jm.qualified_grade)
        );
        let _ = writeln!(out, "JESD51-2A,Theta_JA,{:.4},K/W", jm.theta_ja_k_w);
        let _ = writeln!(out, "JESD51-14,Theta_JC_top,{:.4},K/W", jm.theta_jc_top_k_w);
        let _ = writeln!(out, "JESD51-8,Theta_JB,{:.4},K/W", jm.theta_jb_k_w);
        let _ = writeln!(out, "JESD51-2A,Psi_JT,{:.4},K/W", jm.psi_jt_k_w);
        let _ = writeln!(out, "JESD51-6,Psi_JB,{:.4},K/W", jm.psi_jb_k_w);
        let _ = writeln!(out, "JESD51-12,P_max_at_TA,{:.3},W", jm.p_max_at_ambient_w);
        let _ = writeln!(
            out,
            "JESD51-12,PowerHeadroom,{:.2},%",
            jm.power_headroom_pct
        );
    }

    out
}

pub fn export_thermal_csv(
    path: &Path,
    scene: &ThermalScene3D,
    sol: &ThermalSolution3D,
) -> anyhow::Result<()> {
    let csv = generate_thermal_csv(scene, sol);
    crate::project::write_file_atomic(path, csv.as_bytes())?;
    Ok(())
}

type SvgSeries<'a> = (&'a str, &'a str, Vec<(f64, f64)>);

fn render_svg_line_chart(
    title: &str,
    x_label: &str,
    y_label: &str,
    series: &[SvgSeries<'_>],
) -> String {
    let w = 680.0;
    let h = 230.0;
    let ml = 58.0;
    let mr = 20.0;
    let mt = 28.0;
    let mb = 38.0;
    let pw = w - ml - mr;
    let ph = h - mt - mb;

    let series: Vec<SvgSeries<'_>> = series
        .iter()
        .map(|(name, color, pts)| {
            let mut pts = pts.clone();
            pts.retain(|(x, y)| x.is_finite() && y.is_finite());
            (*name, *color, pts)
        })
        .collect();
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for (_, _, pts) in &series {
        for &(x, y) in pts {
            x_min = x_min.min(x);
            x_max = x_max.max(x);
            y_min = y_min.min(y);
            y_max = y_max.max(y);
        }
    }
    if !x_min.is_finite() || !y_min.is_finite() {
        return String::new();
    }
    let dx = (x_max - x_min).max(1e-6);
    let dy = (y_max - y_min).max(0.5);
    y_min -= 0.06 * dy;
    y_max += 0.08 * dy;
    let dy = (y_max - y_min).max(0.5);

    let mut svg = String::new();
    let _ = writeln!(
        svg,
        "<svg viewBox=\"0 0 {w} {h}\" style=\"width:100%;max-width:720px;background:#0f1420;border-radius:10px;border:1px solid #263147\">"
    );
    let _ = writeln!(
        svg,
        "<text x=\"{ml}\" y=\"19\" fill=\"#e2e8f0\" font-size=\"13\" font-weight=\"600\">{}</text>",
        escape_html(title)
    );
    // Grid lines
    for i in 0..=4 {
        let f = i as f64 / 4.0;
        let gy = mt + ph * (1.0 - f);
        let yv = y_min + f * dy;
        let _ = writeln!(
            svg,
            "<line x1=\"{ml}\" y1=\"{gy:.1}\" x2=\"{}\" y2=\"{gy:.1}\" stroke=\"#1e293b\" stroke-width=\"1\"/>",
            ml + pw
        );
        let _ = writeln!(
            svg,
            "<text x=\"{}\" y=\"{:.1}\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"end\">{yv:.1}</text>",
            ml - 6.0,
            gy + 3.0
        );
    }
    for i in 0..=4 {
        let f = i as f64 / 4.0;
        let gx = ml + pw * f;
        let xv = x_min + f * dx;
        let _ = writeln!(
            svg,
            "<text x=\"{gx:.1}\" y=\"{}\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"middle\">{xv:.1}</text>",
            mt + ph + 15.0
        );
    }
    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"{}\" fill=\"#cbd5e1\" font-size=\"11\" text-anchor=\"middle\">{}</text>",
        ml + pw * 0.5,
        h - 6.0,
        escape_html(x_label)
    );
    let _ = writeln!(
        svg,
        "<text x=\"14\" y=\"{:.1}\" fill=\"#cbd5e1\" font-size=\"11\" transform=\"rotate(-90 14 {:.1})\" text-anchor=\"middle\">{}</text>",
        mt + ph * 0.5,
        mt + ph * 0.5,
        escape_html(y_label)
    );

    let mut legend_x = ml + pw - 10.0;
    for (name, color, pts) in series.iter().rev() {
        if pts.is_empty() {
            continue;
        }
        let mut d = String::new();
        for (idx, &(x, y)) in pts.iter().enumerate() {
            let px = ml + ((x - x_min) / dx) * pw;
            let py = mt + (1.0 - (y - y_min) / dy) * ph;
            if idx == 0 {
                let _ = write!(d, "M{px:.1},{py:.1}");
            } else {
                let _ = write!(d, " L{px:.1},{py:.1}");
            }
        }
        let _ = writeln!(
            svg,
            "<path d=\"{d}\" fill=\"none\" stroke=\"{color}\" stroke-width=\"2.2\" stroke-linejoin=\"round\"/>"
        );
        let _ = writeln!(
            svg,
            "<text x=\"{legend_x:.1}\" y=\"19\" fill=\"{color}\" font-size=\"11\" text-anchor=\"end\" font-weight=\"600\">● {}</text>",
            escape_html(name)
        );
        legend_x -= 95.0;
    }

    let _ = writeln!(svg, "</svg>");
    svg
}

/// Generates a self-contained, print-ready HTML engineering report with KPI cards,
/// embedded 3D thermal snapshot (optional base64 PNG), SVG transient/CFD curves,
/// per-body thermal/stress safety table, and boundary condition log.
pub fn generate_thermal_html(
    scene: &ThermalScene3D,
    sol: &ThermalSolution3D,
    viewport_png_base64: Option<&str>,
) -> String {
    let mut html = String::new();
    let rth_str = sol
        .r_theta_ja_k_w
        .map(|r| format!("{r:.3} K/W"))
        .unwrap_or_else(|| "N/A".into());
    let plain = build_plain_language_diagnosis(scene, sol, None);

    let _ = writeln!(
        html,
        r#"<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>KThermo Engineering Report — {title}</title>
<style>
  :root {{ --bg:#0b101b; --card:#131a29; --border:#243047; --text:#e2e8f0; --muted:#94a3b8; --accent:#fb923c; --ok:#34d399; --warn:#f87171; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:28px; font-family:-apple-system,BlinkMacSystemFont,"Pretendard","Segoe UI",sans-serif; background:var(--bg); color:var(--text); line-height:1.5; }}
  .wrap {{ max-width:1040px; margin:0 auto; }}
  header {{ display:flex; justify-content:space-between; align-items:flex-end; border-bottom:1px solid var(--border); padding-bottom:16px; margin-bottom:22px; }}
  h1 {{ margin:0; font-size:24px; color:#f8fafc; }}
  .subtitle {{ color:var(--muted); font-size:13px; margin-top:4px; }}
  .badge {{ display:inline-block; padding:3px 10px; border-radius:999px; font-size:12px; font-weight:700; }}
  .pass {{ background:rgba(52,211,153,.16); color:var(--ok); border:1px solid rgba(52,211,153,.4); }}
  .caution {{ background:rgba(251,191,36,.16); color:#fbbf24; border:1px solid rgba(251,191,36,.4); }}
  .warn {{ background:rgba(248,113,113,.16); color:var(--warn); border:1px solid rgba(248,113,113,.4); }}
  .exec-card {{ background:linear-gradient(135deg,#131e33 0%,#101829 100%); border:1px solid #334155; border-radius:12px; padding:16px 18px; margin-bottom:20px; }}
  .exec-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:10px; margin:12px 0; }}
  .exec-item {{ background:#0d1422; border:1px solid #223049; border-radius:8px; padding:10px 12px; font-size:13px; }}
  .exec-actions {{ margin:8px 0 0 18px; padding:0; font-size:13px; color:#dbeafe; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:12px; margin-bottom:22px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }}
  .kpi-label {{ font-size:11.5px; color:var(--muted); text-transform:uppercase; letter-spacing:.03em; }}
  .kpi-val {{ font-size:21px; font-weight:700; margin-top:4px; color:#f8fafc; }}
  .kpi-val.hot {{ color:var(--accent); }}
  .section {{ margin-bottom:24px; }}
  h2 {{ font-size:16px; color:#cbd5e1; margin:0 0 10px 0; border-left:3px solid var(--accent); padding-left:10px; }}
  .diag {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 16px; font-size:14px; margin-bottom:20px; }}
  .shot {{ text-align:center; background:#090d16; border:1px solid var(--border); border-radius:12px; padding:12px; margin-bottom:22px; }}
  .shot img {{ max-width:100%; border-radius:8px; }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border-radius:10px; overflow:hidden; border:1px solid var(--border); font-size:13px; }}
  th, td {{ padding:9px 11px; border-bottom:1px solid var(--border); text-align:right; }}
  th {{ background:#182235; color:#cbd5e1; font-weight:600; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align:left; }}
  .charts {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:14px; }}
  footer {{ color:var(--muted); font-size:12px; text-align:center; margin-top:28px; padding-top:14px; border-top:1px solid var(--border); }}
  @media print {{ body {{ background:#fff; color:#111; }} .card, .exec-card, .exec-item, table, .diag {{ background:#fff; border-color:#cbd5e1; }} .exec-actions {{ color:#1e293b; }} th {{ background:#f1f5f9; color:#0f172a; }} }}
</style>
</head>
<body>
<div class="wrap">
<header>
  <div>
    <h1>🔥 KThermo 3D 열전달·유동 엔지니어링 보고서</h1>
    <div class="subtitle">{title} · 격자 {nx}×{ny}×{nz} ({n_bodies} Bodies) · PCG {lin} iters / Newton {nl} iters</div>
  </div>
  <div class="badge {overall_cls}">{overall_lbl}</div>
</header>
<div class="exec-card">
  <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap">
    <div style="font-size:15px;font-weight:700;color:#f8fafc">1페이지 핵심 요약 (Executive &amp; Non-Expert Summary)</div>
    <span class="badge {plain_cls}">{plain_lbl}</span>
  </div>
  <div style="margin-top:8px;font-size:14px;color:#e2e8f0"><b>{plain_headline_ko}</b><br/><span style="color:#94a3b8;font-size:12.5px">{plain_headline_en}</span></div>
  <div class="exec-grid">
    <div class="exec-item"><div class="kpi-label">접촉 안전성 (Touch Safety)</div><div style="margin-top:4px">{touch_ko}</div></div>
    <div class="exec-item"><div class="kpi-label">냉각 방식 · 소음 적합성</div><div style="margin-top:4px">{noise_ko}</div></div>
    <div class="exec-item"><div class="kpi-label">발열 수용 여유 (Headroom)</div><div style="margin-top:4px">{headroom_ko}</div></div>
  </div>
  <div style="font-size:12px;color:#94a3b8;font-weight:600">우선 권장 조치 (Top 3 Actions)</div>
  <ol class="exec-actions">{actions_li}</ol>
</div>
<div class="diag"><b>엔지니어링 진단:</b> {diag_ko}<br/><span style="color:#94a3b8">{diag_en}</span></div>
"#,
        title = escape_html(&scene.title),
        nx = sol.dims[0],
        ny = sol.dims[1],
        nz = sol.dims[2],
        n_bodies = sol.body_summaries.len(),
        lin = sol.linear_iterations,
        nl = sol.nonlinear_iterations,
        overall_cls = if sol
            .body_summaries
            .iter()
            .any(|b| b.t_max_k > b.max_service_t_k || b.max_thermal_stress_mpa > b.yield_mpa)
        {
            "warn"
        } else {
            "pass"
        },
        overall_lbl = if sol
            .body_summaries
            .iter()
            .any(|b| b.t_max_k > b.max_service_t_k || b.max_thermal_stress_mpa > b.yield_mpa)
        {
            "THERMAL / STRESS WARNING"
        } else {
            "ALL BODIES WITHIN LIMITS"
        },
        plain_cls = match plain.level {
            PlainVerdictLevel::Safe => "pass",
            PlainVerdictLevel::Caution => "caution",
            PlainVerdictLevel::Danger => "warn",
        },
        plain_lbl = plain.level.label_ko(),
        plain_headline_ko = escape_html(&plain.headline_ko),
        plain_headline_en = escape_html(&plain.headline_en),
        touch_ko = escape_html(&plain.touch_safety_ko),
        noise_ko = escape_html(&plain.cooling_noise_ko),
        headroom_ko = escape_html(&plain.headroom_ko),
        actions_li = plain
            .actions_ko
            .iter()
            .take(3)
            .map(|a| format!("<li>{}</li>", escape_html(a)))
            .collect::<String>(),
        diag_ko = escape_html(&sol.diagnosis_ko),
        diag_en = escape_html(&sol.diagnosis_en),
    );

    // KPI Cards
    let _ = writeln!(html, "<div class=\"grid\">");
    let kpis = [
        (
            "최고 온도 T_max",
            format!("{:.2} °C", sol.t_max_k - 273.15),
            true,
        ),
        (
            "평균 / 최저 온도",
            format!(
                "{:.1} / {:.1} °C",
                sol.t_mean_k - 273.15,
                sol.t_min_k - 273.15
            ),
            false,
        ),
        ("열저항 R_θ,ja", rth_str, false),
        (
            "총 입력 열량 Q_in",
            format!("{:.2} W", sol.total_heat_in_w),
            false,
        ),
        (
            "에너지 보존 오차",
            format!("{:.4} %", sol.energy_balance_rel_err * 100.0),
            false,
        ),
        (
            "최대 열응력 σ_th",
            format!("{:.1} MPa", sol.max_thermal_stress_mpa),
            false,
        ),
    ];
    for (lbl, val, hot) in kpis {
        let cls = if hot { "kpi-val hot" } else { "kpi-val" };
        let _ = writeln!(
            html,
            "<div class=\"card\"><div class=\"kpi-label\">{lbl}</div><div class=\"{cls}\">{val}</div></div>"
        );
    }
    if let Some(ref cfd) = sol.cfd_result {
        let _ = writeln!(
            html,
            "<div class=\"card\"><div class=\"kpi-label\">CFD 압력강하 ΔP</div><div class=\"kpi-val\">{:.2} Pa</div></div>",
            cfd.pressure_drop_pa
        );
        let _ = writeln!(
            html,
            "<div class=\"card\"><div class=\"kpi-label\">유체 출구온도 / 팬동력</div><div class=\"kpi-val\">{:.1}°C / {:.3}W</div></div>",
            cfd.t_outlet_k - 273.15,
            cfd.pumping_power_w
        );
    }
    let _ = writeln!(html, "</div>");

    let is_base64 = |s: &str| {
        !s.is_empty()
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'='))
    };
    if let Some(b64) = viewport_png_base64.filter(|s| is_base64(s)) {
        let _ = writeln!(
            html,
            "<div class=\"shot\"><img src=\"data:image/png;base64,{b64}\" alt=\"KThermo 3D Thermal Field\"/></div>"
        );
    }

    // Embedded SVG Charts (Transient T(t) and/or CFD T_fluid(x) + h(x))
    let mut charts_html = String::new();
    if sol.transient_frames.len() >= 2 {
        let tmax_pts: Vec<(f64, f64)> = sol
            .transient_frames
            .iter()
            .map(|f| (f.time_s, f.t_max_k - 273.15))
            .collect();
        let tmean_pts: Vec<(f64, f64)> = sol
            .transient_frames
            .iter()
            .map(|f| (f.time_s, f.t_mean_k - 273.15))
            .collect();
        let tmin_pts: Vec<(f64, f64)> = sol
            .transient_frames
            .iter()
            .map(|f| (f.time_s, f.t_min_k - 273.15))
            .collect();
        charts_html.push_str(&render_svg_line_chart(
            "과도 열해석 온도 추이 T(t)",
            "시간 t [s]",
            "온도 [°C]",
            &[
                ("T_max", "#fb923c", tmax_pts),
                ("T_mean", "#38bdf8", tmean_pts),
                ("T_min", "#34d399", tmin_pts),
            ],
        ));
    }
    if let Some(ref cfd) = sol.cfd_result {
        let tf_pts: Vec<(f64, f64)> = cfd
            .slices
            .iter()
            .map(|s| (s.x_stream_m * 1e3, s.t_fluid_k - 273.15))
            .collect();
        charts_html.push_str(&render_svg_line_chart(
            &format!("CFD 유로 온도 상승 T_fluid(x) — {}", cfd.regime_ko),
            "유동 방향 거리 x [mm]",
            "유체 온도 [°C]",
            &[("T_fluid", "#38bdf8", tf_pts)],
        ));
        let h_pts: Vec<(f64, f64)> = cfd
            .slices
            .iter()
            .map(|s| (s.x_stream_m * 1e3, s.h_local_w_m2_k))
            .collect();
        charts_html.push_str(&render_svg_line_chart(
            "CFD 국소 대류 열전달 계수 h(x)",
            "유동 방향 거리 x [mm]",
            "h [W/(m²·K)]",
            &[("h_local", "#a78bfa", h_pts)],
        ));
    }
    if !charts_html.is_empty() {
        let _ = writeln!(
            html,
            "<div class=\"section\"><h2>해석 곡선 (Transient / Conjugate CFD)</h2><div class=\"charts\">{charts_html}</div></div>"
        );
    }

    // Per-body table
    let _ = writeln!(
        html,
        r#"<div class="section"><h2>부품별 온도·열응력 안전성 표</h2>
<table><thead><tr><th>부품명</th><th>재질</th><th>발열 [W]</th><th>최저 [°C]</th><th>평균 [°C]</th><th>최고 [°C]</th><th>허용 [°C]</th><th>열응력 [MPa]</th><th>판정</th></tr></thead><tbody>"#
    );
    for b in &sol.body_summaries {
        let warn = b.t_max_k > b.max_service_t_k || b.max_thermal_stress_mpa > b.yield_mpa;
        let _ = writeln!(
            html,
            "<tr><td>{}</td><td>{}</td><td>{:.2}</td><td>{:.2}</td><td>{:.2}</td><td><b>{:.2}</b></td><td>{:.1}</td><td>{:.2} / {:.0}</td><td><span class=\"badge {}\">{}</span></td></tr>",
            escape_html(&b.name),
            escape_html(&b.material_ko),
            b.heat_power_w,
            b.t_min_k - 273.15,
            b.t_mean_k - 273.15,
            b.t_max_k - 273.15,
            b.max_service_t_k - 273.15,
            b.max_thermal_stress_mpa,
            b.yield_mpa,
            if warn { "warn" } else { "pass" },
            if warn { "주의" } else { "안전" }
        );
    }
    let _ = writeln!(html, "</tbody></table></div>");

    // Design Spec Audit Table
    let _ = writeln!(
        html,
        r#"<div class="section"><h2>실무 설계 기준 적합성 검토 (Overall: {})</h2>
<table><thead><tr><th>검토 항목</th><th>해석 측정값</th><th>설계 요구 기준</th><th>판정</th></tr></thead><tbody>"#,
        escape_html(sol.spec_audit.overall.label_ko())
    );
    for chk in &sol.spec_audit.checks {
        let cls = match chk.verdict {
            crate::solver3d::AuditVerdict::Pass => "pass",
            crate::solver3d::AuditVerdict::Marginal | crate::solver3d::AuditVerdict::Fail => "warn",
        };
        let _ = writeln!(
            html,
            "<tr><td>{}</td><td>{}</td><td>{}</td><td><span class=\"badge {cls}\">{}</span></td></tr>",
            escape_html(&chk.name_ko),
            escape_html(&chk.measured),
            escape_html(&chk.requirement),
            chk.verdict.label_en()
        );
    }
    let _ = writeln!(html, "</tbody></table></div>");

    // Virtual Thermocouple Probes Table
    if !sol.probe_readings.is_empty() {
        let _ = writeln!(
            html,
            r#"<div class="section"><h2>가상 열전대 프로브 측정값 (Virtual Thermocouples)</h2>
<table><thead><tr><th>프로브명</th><th>부품</th><th>좌표 (X, Y, Z) [mm]</th><th>온도 [°C]</th><th>열유속 [W/m²]</th><th>열응력 [MPa]</th></tr></thead><tbody>"#
        );
        for p in &sol.probe_readings {
            let _ = writeln!(
                html,
                "<tr><td>{}</td><td>{}</td><td>({:.1}, {:.1}, {:.1})</td><td><b>{:.2}</b></td><td>{:.0}</td><td>{:.2}</td></tr>",
                escape_html(&p.name),
                escape_html(&p.body_name),
                p.pos_m[0] * 1e3,
                p.pos_m[1] * 1e3,
                p.pos_m[2] * 1e3,
                p.t_c,
                p.heat_flux_w_m2,
                p.thermal_stress_mpa
            );
        }
        let _ = writeln!(html, "</tbody></table></div>");
    }

    // IEC 60747-15 / JEDEC JESD51 Thermal Resistance & Characterization Metrics
    if let Some(ref jm) = sol.jedec_metrics {
        let derating_pts: Vec<(f64, f64)> = jm
            .derating_curve
            .iter()
            .map(|p| (p.t_ambient_c, p.p_max_w))
            .collect();
        let derating_svg = render_svg_line_chart(
            "JEDEC JESD51-12 Thermal Derating Curve P_max(T_A)",
            "Ambient T_A [°C]",
            "P_max [W]",
            &[("P_max [W]", "#38bdf8", derating_pts)],
        );
        let _ = writeln!(
            html,
            r#"<div class="section"><h2>IEC 60747-15 / JEDEC JESD51 반도체 열저항 규격 리포트 ({})</h2>
<p style="color:#94a3b8;font-size:13px;margin:4px 0 12px 0">환경 규격: <b>{}</b> · 온도 등급 판정: <b>{}</b> · 상부 방열 분배율: {:.0}%</p>
<table><thead><tr><th>규격</th><th>지표</th><th>측정값</th><th>산출 근거 / 용도</th></tr></thead><tbody>
<tr><td>JESD51-1</td><td>T_J / T_C,top / T_B / T_A</td><td><b>{:.2}</b> / {:.2} / {:.2} / {:.2} °C</td><td>접합부·패키지 상면·기판 기준온도</td></tr>
<tr><td>JESD51-2A</td><td>θ_JA (Junction-to-Ambient)</td><td><b>{:.4} K/W</b></td><td>(T_J − T_A) / P ({:.2} W)</td></tr>
<tr><td>JESD51-14</td><td>θ_JC,top (Junction-to-Case)</td><td><b>{:.4} K/W</b></td><td>(T_J − T_C,top) / P_top</td></tr>
<tr><td>JESD51-8</td><td>θ_JB (Junction-to-Board)</td><td><b>{:.4} K/W</b></td><td>(T_J − T_B) / P_board</td></tr>
<tr><td>JESD51-2A</td><td><b>Ψ_JT</b> (Junction-to-Top Char.)</td><td><b>{:.4} K/W</b></td><td>실험실 상면 열전대 계측 보정 (T_J = T_C,top + Ψ_JT·P)</td></tr>
<tr><td>JESD51-6</td><td><b>Ψ_JB</b> (Junction-to-Board Char.)</td><td><b>{:.4} K/W</b></td><td>기판 열전대 계측 보정 (T_J = T_B + Ψ_JB·P)</td></tr>
<tr><td>JESD51-12</td><td>최대 허용 전력 P_max (T_A 기준)</td><td><b>{:.2} W</b> (여유 {:+.1}%)</td><td>(T_J,max {:.1}°C − T_A) / θ_JA</td></tr>
</tbody></table>
<div style="margin-top:12px">{derating_svg}</div></div>"#,
            escape_html(&jm.source_body_name),
            escape_html(&jm.environment_std),
            escape_html(&jm.qualified_grade),
            jm.top_heat_fraction * 100.0,
            jm.t_junction_c,
            jm.t_case_top_c,
            jm.t_board_c,
            jm.t_ambient_c,
            jm.theta_ja_k_w,
            jm.power_w,
            jm.theta_jc_top_k_w,
            jm.theta_jb_k_w,
            jm.psi_jt_k_w,
            jm.psi_jb_k_w,
            jm.p_max_at_ambient_w,
            jm.power_headroom_pct,
            jm.t_j_max_limit_c,
        );
    }

    // Boundary Conditions & Contact Interfaces
    let _ = writeln!(
        html,
        r#"<div class="section"><h2>경계조건 및 접촉열저항 (TIM / Face BCs)</h2>
<table><thead><tr><th>구분</th><th>대상</th><th>조건 상세</th></tr></thead><tbody>
<tr><td>기본 대류 / 복사</td><td>전체 외벽</td><td>h = {:.2} W/(m²·K), T_amb = {:.2} °C, 복사 = {}</td></tr>
<tr><td>기본 계면 접촉열저항</td><td>이종 부품 접합면</td><td>R''_c = {:.2} mm²·K/W ({:.3e} m²·K/W)</td></tr>"#,
        scene.h_conv_w_m2_k,
        scene.t_ambient_k - 273.15,
        if scene.enable_radiation {
            "ON (T⁴)"
        } else {
            "OFF"
        },
        scene.default_contact_resistance_m2_k_w * 1e6,
        scene.default_contact_resistance_m2_k_w,
    );
    for ci in &scene.contact_interfaces {
        let _ = writeln!(
            html,
            "<tr><td>지정 접촉열저항</td><td>{} ↔ {}</td><td>R''_c = {:.2} mm²·K/W</td></tr>",
            escape_html(&ci.body_a),
            escape_html(&ci.body_b),
            ci.resistance_m2_k_w * 1e6
        );
    }
    for bc in &scene.face_bcs {
        let target = bc.body_name.as_deref().unwrap_or("전체 부품 (*)");
        let desc = match bc.kind {
            FaceBoundaryKind::Convection { h_w_m2_k, t_amb_k } => {
                format!(
                    "대류 h={h_w_m2_k:.1} W/(m²·K), T∞={:.1}°C",
                    t_amb_k - 273.15
                )
            }
            FaceBoundaryKind::HeatFlux { q_w_m2 } => format!("열유속 q''={q_w_m2:.1} W/m²"),
            FaceBoundaryKind::FixedTemp { t_k } => format!("고정온도 T={:.2}°C", t_k - 273.15),
            FaceBoundaryKind::Adiabatic => "단열 (q'' = 0)".into(),
        };
        let _ = writeln!(
            html,
            "<tr><td>면 경계조건 ({:?})</td><td>{}</td><td>{}</td></tr>",
            bc.side,
            escape_html(target),
            escape_html(&desc)
        );
    }
    let _ = writeln!(
        html,
        "</tbody></table></div><footer>Generated by <b>KThermo v{}</b> — Pure-Rust 3D Thermal FEA/FVM &amp; Conjugate CFD Simulator</footer></div></body></html>",
        env!("CARGO_PKG_VERSION")
    );
    html
}

pub fn export_thermal_html_report(
    path: &Path,
    scene: &ThermalScene3D,
    sol: &ThermalSolution3D,
    viewport_png_base64: Option<&str>,
) -> anyhow::Result<()> {
    let html = generate_thermal_html(scene, sol, viewport_png_base64);
    crate::project::write_file_atomic(path, html.as_bytes())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh3d::ThermalPreset3D;
    use crate::solver3d::solve_thermal_3d;

    #[test]
    fn plain_diagnosis_distinguishes_safe_vs_hot_and_renders_html() {
        let mut safe_scene = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        safe_scene.grid_resolution = 18;
        safe_scene.h_conv_w_m2_k = 120.0;
        let safe_sol = solve_thermal_3d(&safe_scene).expect("safe solve ok");
        let safe_diag = build_plain_language_diagnosis(&safe_scene, &safe_sol, Some(90.0));
        assert_eq!(safe_diag.level, PlainVerdictLevel::Safe);
        assert!(safe_diag.before_after_ko.is_some());
        assert!(!safe_diag.actions_ko.is_empty());

        let html = generate_thermal_html(&safe_scene, &safe_sol, None);
        assert!(html.contains("1페이지 핵심 요약"));
        assert!(html.contains("접촉 안전성"));

        let mut hot_scene = ThermalScene3D::from_preset(ThermalPreset3D::SealedChargerAdapter);
        hot_scene.grid_resolution = 18;
        hot_scene.h_conv_w_m2_k = 5.0;
        let hot_sol = solve_thermal_3d(&hot_scene).expect("hot solve ok");
        let hot_diag = build_plain_language_diagnosis(&hot_scene, &hot_sol, None);
        assert!(matches!(
            hot_diag.level,
            PlainVerdictLevel::Danger | PlainVerdictLevel::Caution
        ));
    }

    #[test]
    fn all_nine_presets_build_valid_scenes() {
        for preset in ThermalPreset3D::ALL {
            let scene = ThermalScene3D::from_preset(preset);
            assert!(!scene.bodies.is_empty(), "{preset:?} must have bodies");
            assert!(preset.default_target_temp_c() > 0.0);
        }
    }

    fn cpu_case() -> (ThermalScene3D, ThermalSolution3D) {
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        scene.grid_resolution = 14;
        let sol = solve_thermal_3d(&scene).unwrap();
        (scene, sol)
    }

    #[test]
    fn csv_cells_cannot_run_formulas_or_break_rows() {
        let (mut scene, mut sol) = cpu_case();
        scene.title = "=HYPERLINK(\"http://x\",\"y\")".into();
        sol.body_summaries[0].name = "@SUM(1+1)*cmd|' /C calc'!A0".into();
        sol.body_summaries[1].name = "+1+cmd|' /C calc'!A0".into();
        let csv = generate_thermal_csv(&scene, &sol);
        assert!(csv.contains("Summary,Title,\"'=HYPERLINK("), "{csv}");
        assert!(csv.contains("\n'@SUM(") && csv.contains("\n'+1+cmd"));
        assert_eq!(escape_csv("a\rb"), "\"a\rb\"");
        assert_eq!(escape_csv("\tx"), "'\tx");
        // Ordinary signed measurements stay as they are
        for plain in ["-5.0 °C", "+12.3 K", "-", "CPU-1", ""] {
            assert_eq!(escape_csv(plain), plain);
        }
    }

    #[test]
    fn csv_keeps_small_contact_resistances() {
        let (mut scene, sol) = cpu_case();
        scene.default_contact_resistance_m2_k_w = 2.5e-7;
        let csv = generate_thermal_csv(&scene, &sol);
        let line = csv
            .lines()
            .find(|l| l.contains("DefaultContactResistance"))
            .unwrap();
        let v: f64 = line.split(',').nth(2).unwrap().parse().unwrap();
        assert!((v - 2.5e-7).abs() < 1e-12, "{line}");
    }

    #[test]
    fn html_drops_a_viewport_image_that_is_not_base64() {
        let (scene, sol) = cpu_case();
        let html = generate_thermal_html(&scene, &sol, Some("AAAA\" onerror=\"alert(1)"));
        assert!(!html.contains("onerror"));
        let html = generate_thermal_html(&scene, &sol, Some("iVBORw0KGgo="));
        assert!(html.contains("data:image/png;base64,iVBORw0KGgo="));
    }

    #[test]
    fn diagnosis_names_the_part_that_is_actually_out_of_limits() {
        let (mut scene, mut sol) = cpu_case();
        scene.criteria.target_max_temp_c = None;
        sol.jedec_metrics = None;
        sol.body_summaries.truncate(2);
        for (b, (name, t_c, limit_c)) in sol
            .body_summaries
            .iter_mut()
            .zip([("Copper", 120.0, 400.0), ("Capacitor", 95.0, 85.0)])
        {
            b.name = name.into();
            b.t_max_k = t_c + 273.15;
            b.max_service_t_k = limit_c + 273.15;
            b.max_thermal_stress_mpa = 1.0;
            b.yield_mpa = 100.0;
        }
        sol.t_max_k = 120.0 + 273.15;
        scene.t_ambient_k = 25.0 + 273.15;
        sol.total_heat_in_w = 70.0;

        let d = build_plain_language_diagnosis(&scene, &sol, None);
        assert_eq!(d.level, PlainVerdictLevel::Danger);
        assert!(
            d.headline_en.contains("'Capacitor' (95.0 C vs 85 C limit)"),
            "{}",
            d.headline_en
        );
        assert!(
            d.headline_ko.contains("'Capacitor'(95.0°C, 허용 85°C)"),
            "{}",
            d.headline_ko
        );
        // 70 W * (85-25)/(95-25) = 60 W, governed by the capacitor and not by the copper block
        assert!(d.headroom_en.contains("~60.0 W"), "{}", d.headroom_en);

        // Overstress with comfortable temperatures: the stress is what has to be reported
        sol.body_summaries[1].t_max_k = 40.0 + 273.15;
        sol.body_summaries[1].max_thermal_stress_mpa = 250.0;
        let d = build_plain_language_diagnosis(&scene, &sol, None);
        assert!(
            d.headline_en
                .contains("'Capacitor' (250 MPa vs 100 MPa yield)"),
            "{}",
            d.headline_en
        );

        // Only the user's own target is missed
        sol.body_summaries[1].max_thermal_stress_mpa = 1.0;
        scene.criteria.target_max_temp_c = Some(100.0);
        let d = build_plain_language_diagnosis(&scene, &sol, None);
        assert!(
            d.headline_en.contains("'Copper' (120.0 C vs 100 C limit)"),
            "{}",
            d.headline_en
        );
    }

    #[test]
    fn charts_skip_undefined_points() {
        let svg = render_svg_line_chart(
            "t",
            "x",
            "y",
            &[(
                "s",
                "#fff",
                vec![
                    (0.0, 1.0),
                    (1.0, f64::NAN),
                    (2.0, f64::INFINITY),
                    (3.0, 2.0),
                ],
            )],
        );
        assert!(
            svg.contains("<path") && !svg.contains("NaN") && !svg.contains("inf"),
            "{svg}"
        );
    }
}
