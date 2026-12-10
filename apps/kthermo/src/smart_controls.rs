//! Ergonomic Engineering Parameter Controls (`SmartParam` / `SmartUsizeParam`) & Unit/Formula Parser.
//!
//! Designed for "Expert Solver Accuracy × Beginner & Mobile-Touch Ease of Adjustment":
//! - Touch- & mouse-friendly `[-]` / `[+]` fine-step buttons (`Shift` = 0.1× micro-step, `Ctrl` = 5× coarse-step)
//! - Mouse-wheel fine-stepping when hovering with `Shift` or `Alt`
//! - In-place engineering unit & arithmetic expression parser (`35mm`, `1.2in`, `120W`, `65*1.5`, `350K`, `2.5bar`)
//! - Optional tri-color physical Safe-Zone track bar (green = recommended, amber = caution, red = extreme)
//! - 1-tap Reset-to-Default (`↺` button or double-click label) & Quick Preset Chips
//! - 2-Stage `SmartChange` distinction: `preview_changed` (while dragging, for <15ms 60fps coarse preview)
//!   vs `committed` (on release / button / preset / Enter, for full-resolution async solve & 1-step Undo).

use egui::{Color32, Pos2, Rect, RichText, Sense, Slider, Stroke, Ui, Vec2};

use crate::i18n::Lang;

/// Target physical unit domain of a numeric parameter so typed unit suffixes convert automatically.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnitDomain {
    Dimensionless,
    Percent,
    /// Target: Watts `[W]` (accepts `mW`, `W`, `kW`, `MW`)
    PowerW,
    /// Target: millimeters `[mm]` (accepts `um`, `µm`, `mm`, `cm`, `m`, `in`, `inch`, `mil`)
    LengthMm,
    /// Target: meters `[m]` (accepts `um`, `µm`, `mm`, `cm`, `m`, `in`, `inch`, `mil`)
    LengthM,
    /// Target: Celsius `[°C]` (accepts `C`, `°C`, `℃`, `K`, `F`, `°F`)
    TempC,
    /// Target: `bar` (accepts `Pa`, `kPa`, `MPa`, `bar`, `atm`, `psi`)
    PressureBar,
    /// Target: `kPa` (accepts `Pa`, `kPa`, `MPa`, `bar`, `atm`, `psi`)
    PressureKpa,
    /// Target: `m/s` (accepts `m/s`, `cm/s`, `km/h`, `fpm`)
    VelocityMs,
    /// Target: `W/(m²·K)`
    ConvectionH,
    /// Target: `mm²·K/W`
    ContactResMm2,
}

/// Interaction outcome returned by [`SmartParam::show`] and [`SmartUsizeParam::show`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SmartChange {
    /// True while the user is actively dragging a slider/drag-value (run fast <15ms live preview).
    pub preview_changed: bool,
    /// True when an edit is finalized (slider released, `[-]`/`[+]`/`[↺]`/preset clicked, or formula entered).
    pub committed: bool,
    /// True on the first frame of a drag or discrete action (ideal trigger to capture 1 coalesced Undo snapshot).
    pub drag_started: bool,
}

impl SmartChange {
    #[inline]
    pub fn any(self) -> bool {
        self.preview_changed || self.committed
    }

    #[inline]
    pub fn merge(&mut self, other: Self) {
        self.preview_changed |= other.preview_changed;
        self.committed |= other.committed;
        self.drag_started |= other.drag_started;
    }
}

/// Quick 1-tap preset pill shown beneath a [`SmartParam`].
#[derive(Clone, Copy, Debug)]
pub struct PresetChip<'a> {
    pub label: &'a str,
    pub value: f64,
}

impl<'a> PresetChip<'a> {
    pub const fn new(label: &'a str, value: f64) -> Self {
        Self { label, value }
    }
}

/// Optional physical guidance zone rendered as a subtle tri-color bar under the slider:
/// `[min .. green_max]` = emerald safe/typical, `[green_max .. amber_max]` = amber caution, `[amber_max .. max]` = coral limit.
#[derive(Clone, Copy, Debug)]
pub struct SafeZoneBand {
    pub green_max: f64,
    pub amber_max: f64,
}

impl SafeZoneBand {
    pub const fn new(green_max: f64, amber_max: f64) -> Self {
        Self {
            green_max,
            amber_max,
        }
    }
}

/// Parses an engineering numeric string with arithmetic (`+`, `-`, `*`, `/`, `(`, `)`) and physical unit suffixes,
/// converting the result into the target [`UnitDomain`].
pub fn parse_engineering_expr(raw: &str, domain: UnitDomain) -> Option<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    // Special top-level affine temperature suffix check (`350K`, `25 + 273.15 K`, `212F`, `75°C`)
    if domain == UnitDomain::TempC {
        if let Some((expr_part, temp_unit)) = split_trailing_temp_unit(trimmed) {
            let v = eval_arith_with_units(expr_part, UnitDomain::Dimensionless)?;
            let c = match temp_unit {
                TempUnit::Celsius => v,
                TempUnit::Kelvin => v - 273.15,
                TempUnit::Fahrenheit => (v - 32.0) * (5.0 / 9.0),
            };
            return c.is_finite().then_some(c);
        }
    }

    // Also allow a trailing unit after a parenthesized expression, e.g. `(65 * 1.5) W` or `(1.2 + 0.3) in`
    if let Some((expr_part, mult)) = split_trailing_multiplicative_unit(trimmed, domain) {
        let v = eval_arith_with_units(expr_part, domain)?;
        let out = v * mult;
        return out.is_finite().then_some(out);
    }

    let out = eval_arith_with_units(trimmed, domain)?;
    out.is_finite().then_some(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TempUnit {
    Celsius,
    Kelvin,
    Fahrenheit,
}

fn split_trailing_temp_unit(s: &str) -> Option<(&str, TempUnit)> {
    for (suf, u) in [
        ("°C", TempUnit::Celsius),
        ("℃", TempUnit::Celsius),
        ("degC", TempUnit::Celsius),
        ("°F", TempUnit::Fahrenheit),
        ("℉", TempUnit::Fahrenheit),
        ("degF", TempUnit::Fahrenheit),
        ("K", TempUnit::Kelvin),
        ("k", TempUnit::Kelvin),
        ("C", TempUnit::Celsius),
        ("c", TempUnit::Celsius),
        ("F", TempUnit::Fahrenheit),
        ("f", TempUnit::Fahrenheit),
    ] {
        if let Some(rest) = s.strip_suffix(suf) {
            let rest = rest.trim();
            // Avoid stripping 'e'/'E' scientific notation; none of K/C/F conflict with 'e',
            // and require rest to end with a digit, '.', or ')'.
            if rest
                .chars()
                .last()
                .is_some_and(|ch| ch.is_ascii_digit() || ch == '.' || ch == ')')
            {
                return Some((rest, u));
            }
        }
    }
    None
}

fn unit_scale_for_token(unit_raw: &str, domain: UnitDomain) -> Option<f64> {
    let u = unit_raw.trim();
    if u.is_empty() {
        return Some(1.0);
    }
    if u == "%" {
        return match domain {
            UnitDomain::Percent => Some(1.0),
            _ => Some(0.01),
        };
    }

    match domain {
        UnitDomain::PowerW => match u {
            "mW" | "mw" => Some(1e-3),
            "W" | "w" => Some(1.0),
            "kW" | "kw" | "KW" => Some(1e3),
            "MW" | "mw_mega" => Some(1e6),
            _ => None,
        },
        UnitDomain::LengthMm => match u.to_ascii_lowercase().as_str() {
            "um" | "µm" => Some(1e-3),
            "mm" => Some(1.0),
            "cm" => Some(10.0),
            "m" => Some(1000.0),
            "in" | "inch" | "inches" | "\"" => Some(25.4),
            "mil" | "mils" => Some(0.0254),
            "ft" => Some(304.8),
            _ => None,
        },
        UnitDomain::LengthM => match u.to_ascii_lowercase().as_str() {
            "um" | "µm" => Some(1e-6),
            "mm" => Some(1e-3),
            "cm" => Some(1e-2),
            "m" => Some(1.0),
            "in" | "inch" | "inches" | "\"" => Some(0.0254),
            "mil" | "mils" => Some(2.54e-5),
            "ft" => Some(0.3048),
            _ => None,
        },
        UnitDomain::PressureBar => match u {
            "Pa" | "pa" => Some(1e-5),
            "kPa" | "kpa" | "KPA" => Some(1e-2),
            "MPa" | "mpa" | "MPA" => Some(10.0),
            "bar" | "Bar" | "BAR" => Some(1.0),
            "mbar" => Some(1e-3),
            "atm" | "ATM" => Some(1.01325),
            "psi" | "PSI" => Some(0.068_947_57),
            _ => None,
        },
        UnitDomain::PressureKpa => match u {
            "Pa" | "pa" => Some(1e-3),
            "kPa" | "kpa" | "KPA" => Some(1.0),
            "MPa" | "mpa" | "MPA" => Some(1e3),
            "bar" | "Bar" | "BAR" => Some(100.0),
            "atm" | "ATM" => Some(101.325),
            "psi" | "PSI" => Some(6.894_757),
            _ => None,
        },
        UnitDomain::VelocityMs => match u.to_ascii_lowercase().as_str() {
            "m/s" | "mps" => Some(1.0),
            "cm/s" => Some(0.01),
            "mm/s" => Some(0.001),
            "km/h" | "kph" => Some(1.0 / 3.6),
            "fpm" | "ft/min" => Some(0.00508),
            _ => None,
        },
        UnitDomain::ConvectionH => match u.to_ascii_lowercase().as_str() {
            "w/m2k" | "w/m²k" | "w/m²·k" | "w/(m²·k)" | "w/(m2k)" => Some(1.0),
            _ => None,
        },
        UnitDomain::ContactResMm2 => match u.to_ascii_lowercase().as_str() {
            "mm2k/w" | "mm²k/w" | "mm²·k/w" => Some(1.0),
            _ => None,
        },
        UnitDomain::Dimensionless | UnitDomain::Percent | UnitDomain::TempC => None,
    }
}

fn split_trailing_multiplicative_unit(s: &str, domain: UnitDomain) -> Option<(&str, f64)> {
    // Only needed when the expression ends with `) <unit>` so token-level unit parsing wouldn't catch it
    let idx = s.rfind(')')?;
    let after = s[idx + 1..].trim();
    if after.is_empty() {
        return None;
    }
    let scale = unit_scale_for_token(after, domain)?;
    Some((&s[..=idx], scale))
}

struct ExprParser<'a> {
    bytes: &'a [u8],
    src: &'a str,
    pos: usize,
    domain: UnitDomain,
}

impl<'a> ExprParser<'a> {
    fn new(src: &'a str, domain: UnitDomain) -> Self {
        Self {
            bytes: src.as_bytes(),
            src,
            pos: 0,
            domain,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn parse_expr(&mut self) -> Option<f64> {
        let mut lhs = self.parse_term()?;
        loop {
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                break;
            }
            let op = self.bytes[self.pos];
            if op == b'+' || op == b'-' {
                self.pos += 1;
                let rhs = self.parse_term()?;
                if op == b'+' {
                    lhs += rhs;
                } else {
                    lhs -= rhs;
                }
            } else {
                break;
            }
        }
        Some(lhs)
    }

    fn parse_term(&mut self) -> Option<f64> {
        let mut lhs = self.parse_unary()?;
        loop {
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                break;
            }
            let op = self.bytes[self.pos];
            if op == b'*' || op == b'/' {
                self.pos += 1;
                let rhs = self.parse_unary()?;
                if op == b'*' {
                    lhs *= rhs;
                } else {
                    if rhs.abs() < 1e-30 {
                        return None;
                    }
                    lhs /= rhs;
                }
            } else {
                break;
            }
        }
        Some(lhs)
    }

    fn parse_unary(&mut self) -> Option<f64> {
        self.skip_ws();
        if self.pos < self.bytes.len() {
            if self.bytes[self.pos] == b'+' {
                self.pos += 1;
                return self.parse_unary();
            }
            if self.bytes[self.pos] == b'-' {
                self.pos += 1;
                return self.parse_unary().map(|v| -v);
            }
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Option<f64> {
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return None;
        }
        if self.bytes[self.pos] == b'(' {
            self.pos += 1;
            let val = self.parse_expr()?;
            self.skip_ws();
            if self.pos >= self.bytes.len() || self.bytes[self.pos] != b')' {
                return None;
            }
            self.pos += 1;
            return Some(val);
        }

        // Parse floating-point literal (supports `12`, `12.5`, `.5`, `1.2e-3`)
        let start = self.pos;
        let mut saw_digit = false;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
            saw_digit = true;
        }
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'.' {
            self.pos += 1;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
                saw_digit = true;
            }
        }
        if !saw_digit {
            return None;
        }
        if self.pos < self.bytes.len()
            && (self.bytes[self.pos] == b'e' || self.bytes[self.pos] == b'E')
        {
            let save = self.pos;
            self.pos += 1;
            if self.pos < self.bytes.len()
                && (self.bytes[self.pos] == b'+' || self.bytes[self.pos] == b'-')
            {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == exp_start {
                self.pos = save;
            }
        }

        let mut num: f64 = self.src[start..self.pos].parse().ok()?;

        // Check optional unit token immediately following the number (e.g., `35mm`, `1.5 in`, `2.5 m/s`, `68%`)
        self.skip_ws();
        let u_start = self.pos;
        while self.pos < self.src.len() {
            let ch = self.src[self.pos..].chars().next()?;
            let is_unit_char = ch.is_alphabetic()
                || matches!(ch, '%' | '°' | '℃' | '℉' | 'µ' | '²' | '·' | '"')
                || (ch == '/'
                    && self.pos > u_start
                    && self.src[self.pos + 1..]
                        .chars()
                        .next()
                        .is_some_and(|nx| nx.is_alphabetic()));
            if is_unit_char {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
        if self.pos > u_start {
            let unit_tok = &self.src[u_start..self.pos];
            let scale = unit_scale_for_token(unit_tok, self.domain)?;
            num *= scale;
        }

        Some(num)
    }
}

fn eval_arith_with_units(s: &str, domain: UnitDomain) -> Option<f64> {
    let mut parser = ExprParser::new(s, domain);
    let val = parser.parse_expr()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return None;
    }
    Some(val)
}

/// High-ergonomics floating-point engineering control with `[-]`/`[+]` fine-stepping,
/// unit/expression entry, `↺` reset-to-default, Safe-Zone color bar, and Quick Preset Chips.
pub struct SmartParam<'a> {
    id_salt: &'a str,
    label: &'a str,
    val: &'a mut f64,
    range: std::ops::RangeInclusive<f64>,
    step: f64,
    default_val: f64,
    suffix: &'a str,
    domain: UnitDomain,
    logarithmic: bool,
    decimals: Option<usize>,
    whitebox_badge: Option<&'a str>,
    safe_zone: Option<SafeZoneBand>,
    presets: &'a [PresetChip<'a>],
    tooltip: Option<&'a str>,
}

impl<'a> SmartParam<'a> {
    pub fn new(
        id_salt: &'a str,
        label: &'a str,
        val: &'a mut f64,
        range: std::ops::RangeInclusive<f64>,
        step: f64,
        default_val: f64,
    ) -> Self {
        Self {
            id_salt,
            label,
            val,
            range,
            step: step.max(1e-6),
            default_val,
            suffix: "",
            domain: UnitDomain::Dimensionless,
            logarithmic: false,
            decimals: None,
            whitebox_badge: None,
            safe_zone: None,
            presets: &[],
            tooltip: None,
        }
    }

    pub fn unit(mut self, suffix: &'a str, domain: UnitDomain) -> Self {
        self.suffix = suffix;
        self.domain = domain;
        self
    }

    pub fn logarithmic(mut self, log: bool) -> Self {
        self.logarithmic = log;
        self
    }

    pub fn decimals(mut self, decimals: usize) -> Self {
        self.decimals = Some(decimals);
        self
    }

    pub fn whitebox(mut self, badge: &'a str) -> Self {
        self.whitebox_badge = Some(badge);
        self
    }

    pub fn safe_zone(mut self, green_max: f64, amber_max: f64) -> Self {
        self.safe_zone = Some(SafeZoneBand::new(green_max, amber_max));
        self
    }

    pub fn presets(mut self, presets: &'a [PresetChip<'a>]) -> Self {
        self.presets = presets;
        self
    }

    pub fn tooltip(mut self, tip: &'a str) -> Self {
        self.tooltip = Some(tip);
        self
    }

    pub fn show(self, ui: &mut Ui, lang: Lang) -> SmartChange {
        let mut out = SmartChange::default();
        let min_v = *self.range.start();
        let max_v = *self.range.end();
        let eps = (self.step * 0.05).max(1e-6);
        let is_non_default = (*self.val - self.default_val).abs() > eps;

        ui.push_id(self.id_salt, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;

            // 1. Header Row: Label (double-click resets) + White-Box physics badge + [↺ Reset]
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                let lbl_resp = ui.add(
                    egui::Label::new(
                        RichText::new(self.label)
                            .size(11.8)
                            .strong()
                            .color(Color32::from_rgb(220, 230, 244)),
                    )
                    .sense(Sense::click()),
                );
                let base_tip = lang.pick(
                    "숫자 클릭: 단위·수식 직접 입력 (예: 35mm, 65*1.2, 350K) | Shift+클릭/드래그: 1/10 정밀 조절 | 라벨 더블클릭: 기본값 복원",
                    "Click value to type expressions/units (e.g. 35mm, 65*1.2, 350K) | Shift: 1/10 fine adjust | Double-click label: reset",
                );
                let full_tip = if let Some(t) = self.tooltip {
                    format!("{t}\n\n💡 {base_tip}")
                } else {
                    format!("💡 {base_tip}")
                };
                if lbl_resp.on_hover_text(full_tip).double_clicked() && is_non_default {
                    *self.val = self.default_val.clamp(min_v, max_v);
                    out.drag_started = true;
                    out.committed = true;
                }

                if let Some(wb) = self.whitebox_badge {
                    egui::Frame::NONE
                        .fill(Color32::from_rgb(20, 36, 56))
                        .stroke(Stroke::new(0.8, Color32::from_rgb(56, 118, 176)))
                        .corner_radius(4.0)
                        .inner_margin(egui::Margin::symmetric(5, 1))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(wb)
                                    .size(10.0)
                                    .monospace()
                                    .color(Color32::from_rgb(125, 211, 252)),
                            );
                        });
                }

                if is_non_default {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let rst_tip = format!(
                            "{}: {:.4}{}",
                            lang.pick("기본값으로 복원", "Reset to default"),
                            self.default_val,
                            self.suffix
                        );
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("↺")
                                        .size(11.0)
                                        .strong()
                                        .color(Color32::from_rgb(147, 197, 253)),
                                )
                                .fill(Color32::from_rgb(24, 36, 54))
                                .corner_radius(5.0)
                                .min_size(Vec2::new(22.0, 18.0)),
                            )
                            .on_hover_text(rst_tip)
                            .clicked()
                        {
                            *self.val = self.default_val.clamp(min_v, max_v);
                            out.drag_started = true;
                            out.committed = true;
                        }
                    });
                }
            });

            // 2. Control Row: [ - ]  [ ====== Slider + Formula Value Box ====== ]  [ + ]
            let mods = ui.input(|i| i.modifiers);
            let eff_step = if mods.shift {
                (self.step * 0.1).max(1e-6)
            } else if mods.ctrl || mods.command {
                self.step * 5.0
            } else {
                self.step
            };

            let mut slider_rect_opt: Option<Rect> = None;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let btn_sz = Vec2::new(25.0, 24.0);

                if ui
                    .add_enabled(
                        *self.val > min_v + 1e-9,
                        egui::Button::new(RichText::new("−").size(13.0).strong())
                            .fill(Color32::from_rgb(28, 36, 52))
                            .corner_radius(5.0)
                            .min_size(btn_sz),
                    )
                    .on_hover_text(lang.pick(
                        "미세 감소 (Shift: 1/10 스텝, Ctrl: 5배 스텝)",
                        "Step down (Shift: 0.1x, Ctrl: 5x)",
                    ))
                    .clicked()
                {
                    *self.val = (*self.val - eff_step).clamp(min_v, max_v);
                    out.drag_started = true;
                    out.committed = true;
                }

                // Allocate slider width leaving room for [+] button and unit-suffixed value box on the right
                let avail_w = (ui.available_width() - btn_sz.x - 8.0).max(90.0);
                let prev_slider_w = ui.spacing().slider_width;
                let value_box_w = 88.0_f32;
                ui.spacing_mut().slider_width = (avail_w - value_box_w).max(46.0);

                let domain = self.domain;
                let mut slider = Slider::new(self.val, self.range.clone())
                    .logarithmic(self.logarithmic)
                    .smart_aim(!mods.shift)
                    .suffix(self.suffix)
                    .custom_parser(move |s| parse_engineering_expr(s, domain));
                if let Some(d) = self.decimals {
                    slider = slider.fixed_decimals(d);
                } else if self.step >= 1.0 && !self.logarithmic {
                    slider = slider.max_decimals(1);
                } else {
                    slider = slider.max_decimals(3);
                }
                if mods.shift && !self.logarithmic {
                    slider = slider.step_by((self.step * 0.1).max(1e-5));
                }

                let resp = ui.add(slider);
                ui.spacing_mut().slider_width = prev_slider_w;
                slider_rect_opt = Some(resp.rect);

                if resp.drag_started() {
                    out.drag_started = true;
                }
                if resp.changed() {
                    if resp.dragged() {
                        out.preview_changed = true;
                    } else {
                        out.drag_started = true;
                        out.committed = true;
                    }
                }
                if resp.drag_stopped() {
                    out.committed = true;
                }

                // Mouse-wheel fine adjust when hovering with Shift or Alt held (prevents accidental scroll-area hijacking)
                if resp.hovered() && (mods.shift || mods.alt) {
                    let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
                    if scroll_y.abs() > 0.5 {
                        let dir = if scroll_y > 0.0 { 1.0 } else { -1.0 };
                        *self.val = (*self.val + dir * eff_step).clamp(min_v, max_v);
                        out.drag_started = true;
                        out.committed = true;
                    }
                }

                if ui
                    .add_enabled(
                        *self.val < max_v - 1e-9,
                        egui::Button::new(RichText::new("+").size(13.0).strong())
                            .fill(Color32::from_rgb(28, 36, 52))
                            .corner_radius(5.0)
                            .min_size(btn_sz),
                    )
                    .on_hover_text(lang.pick(
                        "미세 증가 (Shift: 1/10 스텝, Ctrl: 5배 스텝)",
                        "Step up (Shift: 0.1x, Ctrl: 5x)",
                    ))
                    .clicked()
                {
                    *self.val = (*self.val + eff_step).clamp(min_v, max_v);
                    out.drag_started = true;
                    out.committed = true;
                }
            });

            // 3. Optional Physical Safe-Zone Color Track Band
            if let (Some(sz), Some(s_rect)) = (self.safe_zone, slider_rect_opt) {
                let track_w = (s_rect.width() - 88.0).max(44.0);
                let bar_h = 3.2;
                let (band_rect, _) =
                    ui.allocate_exact_size(Vec2::new(s_rect.width(), 5.0), Sense::hover());
                let x0 = band_rect.left() + 29.0;
                let x1 = (x0 + track_w).min(band_rect.right() - 4.0);
                if x1 > x0 + 20.0 {
                    let norm = |v: f64| -> f32 {
                        if self.logarithmic && min_v > 0.0 && max_v > min_v {
                            ((v.max(min_v).ln() - min_v.ln()) / (max_v.ln() - min_v.ln()))
                                .clamp(0.0, 1.0) as f32
                        } else {
                            ((v - min_v) / (max_v - min_v).max(1e-9)).clamp(0.0, 1.0) as f32
                        }
                    };
                    let fg = norm(sz.green_max);
                    let fa = norm(sz.amber_max).max(fg);
                    let fv = norm(*self.val);
                    let w = x1 - x0;
                    let y = band_rect.center().y - bar_h * 0.5;
                    let p = ui.painter();

                    if fg > 0.005 {
                        p.rect_filled(
                            Rect::from_min_max(Pos2::new(x0, y), Pos2::new(x0 + w * fg, y + bar_h)),
                            1.5,
                            Color32::from_rgba_unmultiplied(34, 197, 94, 155),
                        );
                    }
                    if fa > fg + 0.005 {
                        p.rect_filled(
                            Rect::from_min_max(
                                Pos2::new(x0 + w * fg, y),
                                Pos2::new(x0 + w * fa, y + bar_h),
                            ),
                            1.5,
                            Color32::from_rgba_unmultiplied(245, 158, 11, 155),
                        );
                    }
                    if fa < 0.995 {
                        p.rect_filled(
                            Rect::from_min_max(
                                Pos2::new(x0 + w * fa, y),
                                Pos2::new(x1, y + bar_h),
                            ),
                            1.5,
                            Color32::from_rgba_unmultiplied(239, 68, 68, 155),
                        );
                    }
                    p.circle_filled(
                        Pos2::new(x0 + w * fv, y + bar_h * 0.5),
                        2.6,
                        Color32::from_rgb(248, 250, 252),
                    );
                }
            }

            // 4. Optional Quick-Preset Chips Row
            if !self.presets.is_empty() {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
                    let tol = (self.step * 0.35).max(1e-4);
                    for chip in self.presets {
                        let active = (*self.val - chip.value).abs() <= tol;
                        let btn = egui::Button::new(
                            RichText::new(chip.label).size(10.4).color(if active {
                                Color32::WHITE
                            } else {
                                Color32::from_rgb(176, 192, 214)
                            }),
                        )
                        .fill(if active {
                            Color32::from_rgb(37, 99, 235)
                        } else {
                            Color32::from_rgb(23, 30, 44)
                        })
                        .stroke(Stroke::new(
                            0.8,
                            if active {
                                Color32::from_rgb(96, 165, 250)
                            } else {
                                Color32::from_rgb(44, 56, 78)
                            },
                        ))
                        .corner_radius(10.0)
                        .min_size(Vec2::new(0.0, 20.0));
                        if ui.add(btn).clicked() {
                            *self.val = chip.value.clamp(min_v, max_v);
                            out.drag_started = true;
                            out.committed = true;
                        }
                    }
                });
            }
        });

        out
    }
}

/// Ergonomic integer (`usize`) engineering parameter control (fin count, grid resolution, sample count).
pub struct SmartUsizeParam<'a> {
    id_salt: &'a str,
    label: &'a str,
    val: &'a mut usize,
    range: std::ops::RangeInclusive<usize>,
    step: usize,
    default_val: usize,
    suffix: &'a str,
    whitebox_badge: Option<&'a str>,
    presets: &'a [(&'a str, usize)],
}

impl<'a> SmartUsizeParam<'a> {
    pub fn new(
        id_salt: &'a str,
        label: &'a str,
        val: &'a mut usize,
        range: std::ops::RangeInclusive<usize>,
        step: usize,
        default_val: usize,
    ) -> Self {
        Self {
            id_salt,
            label,
            val,
            range,
            step: step.max(1),
            default_val,
            suffix: "",
            whitebox_badge: None,
            presets: &[],
        }
    }

    pub fn suffix(mut self, suffix: &'a str) -> Self {
        self.suffix = suffix;
        self
    }

    pub fn whitebox(mut self, badge: &'a str) -> Self {
        self.whitebox_badge = Some(badge);
        self
    }

    pub fn presets(mut self, presets: &'a [(&'a str, usize)]) -> Self {
        self.presets = presets;
        self
    }

    pub fn show(self, ui: &mut Ui, lang: Lang) -> SmartChange {
        let mut tmp = *self.val as f64;
        let chip_vec: Vec<PresetChip<'a>> = self
            .presets
            .iter()
            .map(|&(lbl, v)| PresetChip::new(lbl, v as f64))
            .collect();
        let mut sp = SmartParam::new(
            self.id_salt,
            self.label,
            &mut tmp,
            (*self.range.start() as f64)..=(*self.range.end() as f64),
            self.step as f64,
            self.default_val as f64,
        )
        .decimals(0)
        .unit(self.suffix, UnitDomain::Dimensionless)
        .presets(&chip_vec);
        if let Some(wb) = self.whitebox_badge {
            sp = sp.whitebox(wb);
        }
        let ch = sp.show(ui, lang);
        if ch.any() {
            *self.val = (tmp.round() as usize).clamp(*self.range.start(), *self.range.end());
        }
        ch
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arithmetic_expressions() {
        assert_eq!(
            parse_engineering_expr("65 * 1.5", UnitDomain::PowerW),
            Some(97.5)
        );
        assert_eq!(
            parse_engineering_expr("(30 + 15) / 2", UnitDomain::Dimensionless),
            Some(22.5)
        );
        assert_eq!(
            parse_engineering_expr("-12.5 + 2.5", UnitDomain::TempC),
            Some(-10.0)
        );
    }

    #[test]
    fn test_length_and_power_units() {
        let mm = parse_engineering_expr("1.0 in + 10 mm", UnitDomain::LengthMm).unwrap();
        assert!((mm - 35.4).abs() < 1e-6);

        let m = parse_engineering_expr("45mm", UnitDomain::LengthM).unwrap();
        assert!((m - 0.045).abs() < 1e-8);

        let w = parse_engineering_expr("0.25 kW", UnitDomain::PowerW).unwrap();
        assert!((w - 250.0).abs() < 1e-6);

        let w2 = parse_engineering_expr("(60 + 40) mW", UnitDomain::PowerW).unwrap();
        assert!((w2 - 0.1).abs() < 1e-6);
    }

    #[test]
    fn test_temperature_and_pressure_units() {
        let c_from_k = parse_engineering_expr("348.15 K", UnitDomain::TempC).unwrap();
        assert!((c_from_k - 75.0).abs() < 1e-6);

        let c_from_f = parse_engineering_expr("212°F", UnitDomain::TempC).unwrap();
        assert!((c_from_f - 100.0).abs() < 1e-6);

        let bar_from_kpa = parse_engineering_expr("500 kPa", UnitDomain::PressureBar).unwrap();
        assert!((bar_from_kpa - 5.0).abs() < 1e-6);

        let kpa_from_bar = parse_engineering_expr("1.5 bar", UnitDomain::PressureKpa).unwrap();
        assert!((kpa_from_bar - 150.0).abs() < 1e-6);
    }

    #[test]
    fn test_invalid_inputs_return_none() {
        assert_eq!(parse_engineering_expr("", UnitDomain::PowerW), None);
        assert_eq!(parse_engineering_expr("10 / 0", UnitDomain::PowerW), None);
        assert_eq!(
            parse_engineering_expr("35 lightyears", UnitDomain::LengthMm),
            None
        );
        assert_eq!(parse_engineering_expr("(10 + 5", UnitDomain::PowerW), None);
    }
}
