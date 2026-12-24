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

use egui::{Color32, Pos2, Rect, RichText, Sense, Slider, SliderClamping, Stroke, Ui, Vec2};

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

/// Whole wheel notches turned this frame, consuming the scroll so the surrounding panel stays put.
///
/// Reads the raw wheel events: egui spreads one notch over several smoothed frames (each would commit a solve)
/// and turns `Shift`+wheel into horizontal scrolling.
fn take_wheel_notches(ui: &Ui) -> f64 {
    const POINTS_PER_NOTCH: f32 = 50.0;
    let id = egui::Id::new("smart_param_wheel_remainder");
    let turned: f32 = ui.input_mut(|i| {
        i.smooth_scroll_delta = Vec2::ZERO;
        i.events
            .iter()
            .filter_map(|e| match e {
                egui::Event::MouseWheel { unit, delta, .. } => {
                    let d = if delta.y.abs() >= delta.x.abs() {
                        delta.y
                    } else {
                        delta.x
                    };
                    Some(match unit {
                        egui::MouseWheelUnit::Point => d / POINTS_PER_NOTCH,
                        egui::MouseWheelUnit::Line | egui::MouseWheelUnit::Page => d,
                    })
                }
                _ => None,
            })
            .sum()
    });
    let total = ui.data(|d| d.get_temp::<f32>(id)).unwrap_or(0.0) + turned;
    let whole = total.trunc();
    ui.data_mut(|d| d.insert_temp(id, total - whole));
    f64::from(whole)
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
///
/// - A unit belongs to the number or group it follows: `10 mm + (1.2+0.3) in` is 48.1 mm.
/// - A plain fraction followed by a unit is a fraction of that unit: `1/2in` is half an inch.
/// - A bare number is read in the unit the control displays.
/// - Temperatures are absolute; what is added to or subtracted from them is a difference (`20°C + 9°F` = 25 °C).
/// - The result must be a plain number or carry the unit once; `2mm * 3mm` is rejected instead of misread.
pub fn parse_engineering_expr(raw: &str, domain: UnitDomain) -> Option<f64> {
    let src = normalize_input(raw);
    let mut parser = ExprParser {
        src: &src,
        pos: 0,
        domain,
        depth: 0,
    };
    let q = parser.parse_expr()?;
    parser.skip_ws();
    if parser.pos != src.len() {
        return None;
    }
    let out = match q.unit {
        Unit::None | Unit::Scaled(1) => q.v,
        Unit::Scaled(_) => return None,
        Unit::Temp(TempUnit::Celsius) => q.v,
        Unit::Temp(TempUnit::Kelvin) => q.v - 273.15,
        Unit::Temp(TempUnit::Fahrenheit) => (q.v - 32.0) * (5.0 / 9.0),
    };
    out.is_finite().then_some(out)
}

/// Folds what Korean/CJK keyboards and pasted datasheets produce into the ASCII grammar:
/// full-width digits, typographic operators, both micro signs, CJK unit glyphs and `1,200` grouping.
fn normalize_input(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.trim().chars() {
        let folded = match ch {
            '\u{FF01}'..='\u{FF5E}' => char::from_u32(ch as u32 - 0xFEE0).unwrap_or(ch),
            '\u{00A0}' | '\u{202F}' | '\u{3000}' => ' ',
            '\u{2212}' | '\u{2013}' => '-',
            '\u{00D7}' | '\u{2715}' => '*',
            '\u{00F7}' => '/',
            '\u{22C5}' | '\u{2219}' => '\u{00B7}',
            '\u{03BC}' | '\u{00B5}' => 'u',
            '\u{00B2}' => '2',
            '\u{212A}' => 'K',
            other => {
                let glyph = match other {
                    '\u{2103}' => "\u{00B0}C",
                    '\u{2109}' => "\u{00B0}F",
                    '\u{339B}' => "um",
                    '\u{339C}' => "mm",
                    '\u{339D}' => "cm",
                    '\u{33BD}' => "mW",
                    '\u{33BE}' => "kW",
                    '\u{33BF}' => "MW",
                    '\u{33A9}' => "Pa",
                    '\u{33AA}' => "kPa",
                    '\u{33AB}' => "MPa",
                    '\u{33A7}' => "m/s",
                    _ => "",
                };
                if glyph.is_empty() {
                    out.push(other);
                } else {
                    out.push_str(glyph);
                }
                continue;
            }
        };
        out.push(folded);
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TempUnit {
    Celsius,
    Kelvin,
    Fahrenheit,
}

impl TempUnit {
    /// Kelvin per degree of this scale (for temperature differences).
    fn kelvin_per_degree(self) -> f64 {
        match self {
            Self::Celsius | Self::Kelvin => 1.0,
            Self::Fahrenheit => 5.0 / 9.0,
        }
    }
}

/// What a parsed value is measured in. `Scaled(n)`: the domain's unit to the power `n`, already converted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unit {
    None,
    Scaled(i32),
    Temp(TempUnit),
}

#[derive(Clone, Copy, Debug)]
struct Quantity {
    v: f64,
    unit: Unit,
    /// Conversion factor of a unit written directly after a number literal, so `1/2in` can be read as `(1/2) in`.
    literal_scale: Option<f64>,
}

impl Quantity {
    fn plain(v: f64) -> Self {
        Self {
            v,
            unit: Unit::None,
            literal_scale: None,
        }
    }

    fn add(self, rhs: Self, sign: f64) -> Option<Self> {
        let (v, unit) = match (self.unit, rhs.unit) {
            (Unit::Temp(a), Unit::Temp(b)) => {
                let delta = rhs.v * b.kelvin_per_degree() / a.kelvin_per_degree();
                (self.v + sign * delta, self.unit)
            }
            // A bare number takes the unit of the other operand's domain.
            (Unit::None, u) | (u, Unit::None) => (self.v + sign * rhs.v, u),
            (Unit::Scaled(a), Unit::Scaled(b)) if a == b => (self.v + sign * rhs.v, self.unit),
            _ => return None,
        };
        Some(Self {
            v,
            unit,
            literal_scale: None,
        })
    }

    fn mul(self, rhs: Self) -> Option<Self> {
        let unit = match (self.unit, rhs.unit) {
            (Unit::None, u) | (u, Unit::None) => u,
            (Unit::Scaled(a), Unit::Scaled(b)) => Unit::from_exponent(a + b),
            _ => return None,
        };
        Some(Self {
            v: self.v * rhs.v,
            unit,
            literal_scale: None,
        })
    }

    fn div(self, rhs: Self) -> Option<Self> {
        if rhs.v.abs() < 1e-30 {
            return None;
        }
        let (v, unit) = match (self.unit, rhs.unit) {
            (u, Unit::None) => (self.v / rhs.v, u),
            (Unit::None, Unit::Temp(t)) => (self.v / rhs.v, Unit::Temp(t)),
            (Unit::None, Unit::Scaled(1)) if rhs.literal_scale.is_some() => {
                let scale = rhs.literal_scale?;
                (self.v * scale * scale / rhs.v, Unit::Scaled(1))
            }
            (Unit::None, Unit::Scaled(b)) => (self.v / rhs.v, Unit::from_exponent(-b)),
            (Unit::Scaled(a), Unit::Scaled(b)) => (self.v / rhs.v, Unit::from_exponent(a - b)),
            _ => return None,
        };
        Some(Self {
            v,
            unit,
            literal_scale: None,
        })
    }
}

impl Unit {
    fn from_exponent(n: i32) -> Self {
        if n == 0 {
            Self::None
        } else {
            Self::Scaled(n)
        }
    }
}

const LENGTH_UNITS_M: &[(&str, f64)] = &[
    ("um", 1e-6),
    ("mm", 1e-3),
    ("cm", 1e-2),
    ("m", 1.0),
    ("in", 0.0254),
    ("inch", 0.0254),
    ("inches", 0.0254),
    ("\"", 0.0254),
    ("mil", 2.54e-5),
    ("mils", 2.54e-5),
    ("ft", 0.3048),
];
/// Letter case matters here: `mW`/`MW` and `mPa`/`MPa` differ by nine orders of magnitude.
const POWER_UNITS_W: &[(&str, f64)] = &[
    ("mW", 1e-3),
    ("mw", 1e-3),
    ("W", 1.0),
    ("w", 1.0),
    ("kW", 1e3),
    ("kw", 1e3),
    ("KW", 1e3),
    ("MW", 1e6),
];
const PRESSURE_UNITS_PA: &[(&str, f64)] = &[
    ("Pa", 1.0),
    ("pa", 1.0),
    ("kPa", 1e3),
    ("kpa", 1e3),
    ("KPA", 1e3),
    ("MPa", 1e6),
    ("mpa", 1e6),
    ("MPA", 1e6),
    ("bar", 1e5),
    ("Bar", 1e5),
    ("BAR", 1e5),
    ("mbar", 1e2),
    ("atm", 101_325.0),
    ("ATM", 101_325.0),
    ("psi", 6_894.757),
    ("PSI", 6_894.757),
];
const VELOCITY_UNITS_M_S: &[(&str, f64)] = &[
    ("m/s", 1.0),
    ("mps", 1.0),
    ("cm/s", 1e-2),
    ("mm/s", 1e-3),
    ("km/h", 1.0 / 3.6),
    ("kph", 1.0 / 3.6),
    ("fpm", 0.00508),
    ("ft/min", 0.00508),
];
const CONVECTION_UNITS: &[(&str, f64)] = &[
    ("w/m2k", 1.0),
    ("w/m2 k", 1.0),
    ("w/m2\u{00B7}k", 1.0),
    ("w/m2/k", 1.0),
    ("w/(m2k)", 1.0),
    ("w/(m2 k)", 1.0),
    ("w/(m2\u{00B7}k)", 1.0),
    ("w/(m2*k)", 1.0),
];
const CONTACT_UNITS_MM2: &[(&str, f64)] = &[
    ("mm2k/w", 1.0),
    ("mm2 k/w", 1.0),
    ("mm2\u{00B7}k/w", 1.0),
    ("mm2*k/w", 1.0),
    ("m2k/w", 1e6),
    ("m2 k/w", 1e6),
    ("m2\u{00B7}k/w", 1e6),
    ("m2*k/w", 1e6),
];
const TEMP_UNITS: &[(&str, TempUnit)] = &[
    ("\u{00B0}c", TempUnit::Celsius),
    ("degc", TempUnit::Celsius),
    ("c", TempUnit::Celsius),
    ("\u{B3C4}", TempUnit::Celsius),
    ("\u{00B0}f", TempUnit::Fahrenheit),
    ("degf", TempUnit::Fahrenheit),
    ("f", TempUnit::Fahrenheit),
    ("k", TempUnit::Kelvin),
];

/// Longest entry of `table` that `s` starts with and that is not merely the beginning of a longer word.
fn match_unit<T: Copy>(s: &str, table: &[(&str, T)], ignore_case: bool) -> Option<(usize, T)> {
    table
        .iter()
        .filter(|(name, _)| {
            s.get(..name.len()).is_some_and(|head| {
                if ignore_case {
                    head.eq_ignore_ascii_case(name)
                } else {
                    head == *name
                }
            }) && !s[name.len()..]
                .chars()
                .next()
                .is_some_and(|c| c.is_alphanumeric() && name.ends_with(char::is_alphanumeric))
        })
        .max_by_key(|(name, _)| name.len())
        .map(|&(name, t)| (name.len(), t))
}

/// Nested parentheses/signs beyond this are not something a person types.
const MAX_EXPR_DEPTH: usize = 64;

struct ExprParser<'a> {
    src: &'a str,
    pos: usize,
    domain: UnitDomain,
    depth: usize,
}

impl ExprParser<'_> {
    fn rest(&self) -> &str {
        &self.src[self.pos..]
    }

    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn eat(&mut self, ch: char) -> bool {
        let hit = self.peek() == Some(ch);
        if hit {
            self.pos += ch.len_utf8();
        }
        hit
    }

    fn skip_ws(&mut self) {
        let trimmed = self.rest().trim_start().len();
        self.pos = self.src.len() - trimmed;
    }

    fn parse_expr(&mut self) -> Option<Quantity> {
        let mut lhs = self.parse_term()?;
        loop {
            self.skip_ws();
            let sign = if self.eat('+') {
                1.0
            } else if self.eat('-') {
                -1.0
            } else {
                return Some(lhs);
            };
            lhs = lhs.add(self.parse_term()?, sign)?;
        }
    }

    fn parse_term(&mut self) -> Option<Quantity> {
        let mut lhs = self.parse_unary()?;
        loop {
            self.skip_ws();
            if self.eat('*') || self.eat('\u{00B7}') {
                lhs = lhs.mul(self.parse_unary()?)?;
            } else if self.eat('/') {
                lhs = lhs.div(self.parse_unary()?)?;
            } else {
                return Some(lhs);
            }
        }
    }

    fn parse_unary(&mut self) -> Option<Quantity> {
        let mut negative = false;
        loop {
            self.skip_ws();
            if self.eat('-') {
                negative = !negative;
            } else if !self.eat('+') {
                break;
            }
        }
        let mut q = self.parse_primary()?;
        if negative {
            q.v = -q.v;
        }
        Some(q)
    }

    fn parse_primary(&mut self) -> Option<Quantity> {
        if self.eat('(') {
            self.depth += 1;
            if self.depth > MAX_EXPR_DEPTH {
                return None;
            }
            let inner = self.parse_expr()?;
            self.skip_ws();
            if !self.eat(')') {
                return None;
            }
            self.depth -= 1;
            let mut q = self.apply_unit(Quantity {
                literal_scale: None,
                ..inner
            })?;
            q.literal_scale = None;
            return Some(q);
        }
        let num = self.parse_number()?;
        self.apply_unit(Quantity::plain(num))
    }

    /// Applies the unit written right after a number or a closing parenthesis, if there is one.
    fn apply_unit(&mut self, q: Quantity) -> Option<Quantity> {
        let start = self.pos;
        self.skip_ws();
        if self.eat('%') {
            let scale = if self.domain == UnitDomain::Percent {
                1.0
            } else {
                0.01
            };
            return Some(Quantity {
                v: q.v * scale,
                ..q
            });
        }
        if self.domain == UnitDomain::TempC {
            let Some((len, t)) = match_unit(self.rest(), TEMP_UNITS, true) else {
                self.pos = start;
                return Some(q);
            };
            self.pos += len;
            return (q.unit == Unit::None).then_some(Quantity {
                unit: Unit::Temp(t),
                ..q
            });
        }
        let (table, ignore_case, per_target): (&[(&str, f64)], bool, f64) = match self.domain {
            UnitDomain::PowerW => (POWER_UNITS_W, false, 1.0),
            UnitDomain::LengthMm => (LENGTH_UNITS_M, true, 1e3),
            UnitDomain::LengthM => (LENGTH_UNITS_M, true, 1.0),
            UnitDomain::PressureBar => (PRESSURE_UNITS_PA, false, 1e-5),
            UnitDomain::PressureKpa => (PRESSURE_UNITS_PA, false, 1e-3),
            UnitDomain::VelocityMs => (VELOCITY_UNITS_M_S, true, 1.0),
            UnitDomain::ConvectionH => (CONVECTION_UNITS, true, 1.0),
            UnitDomain::ContactResMm2 => (CONTACT_UNITS_MM2, true, 1.0),
            UnitDomain::Dimensionless | UnitDomain::Percent | UnitDomain::TempC => {
                (&[], false, 1.0)
            }
        };
        let Some((len, scale)) = match_unit(self.rest(), table, ignore_case) else {
            self.pos = start;
            return Some(q);
        };
        self.pos += len;
        let scale = scale * per_target;
        (q.unit == Unit::None).then_some(Quantity {
            v: q.v * scale,
            unit: Unit::Scaled(1),
            literal_scale: Some(scale),
        })
    }

    /// Floating-point literal: `12`, `12.5`, `.5`, `1.2e-3`, `1,200`.
    fn parse_number(&mut self) -> Option<f64> {
        let bytes = self.src.as_bytes();
        let start = self.pos;
        let mut i = start;
        let digits = |mut k: usize| {
            while bytes.get(k).is_some_and(u8::is_ascii_digit) {
                k += 1;
            }
            k
        };
        i = digits(i);
        let int_len = i - start;
        // Thousands separators: every group after the first must have exactly three digits.
        if (1..=3).contains(&int_len) {
            while bytes.get(i) == Some(&b',') {
                let group = digits(i + 1);
                if group - (i + 1) != 3 {
                    return None;
                }
                i = group;
            }
        }
        let mut n_digits = int_len;
        if bytes.get(i) == Some(&b'.') {
            let frac = digits(i + 1);
            n_digits += frac - (i + 1);
            i = frac;
        }
        if n_digits == 0 {
            return None;
        }
        if matches!(bytes.get(i), Some(b'e' | b'E')) {
            let sign = usize::from(matches!(bytes.get(i + 1), Some(b'+' | b'-')));
            let exp = digits(i + 1 + sign);
            if exp > i + 1 + sign {
                i = exp;
            }
        }
        self.pos = i;
        self.src[start..i].replace(',', "").parse().ok()
    }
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
        // A NaN also counts as "not the default", so the reset button offers a way out of it.
        let is_non_default = self.val.is_nan() || (*self.val - self.default_val).abs() > eps;
        // A value loaded from a project or CAD file may lie outside the slider span: keep it until it is edited.
        let lo = min_v.min(*self.val);
        let hi = max_v.max(*self.val);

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
                // Follows the style's interactive height, which mobile layouts raise for touch.
                let btn_h = ui.spacing().interact_size.y.max(24.0);
                let btn_sz = Vec2::new(btn_h.max(25.0), btn_h);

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
                    *self.val = (*self.val - eff_step).clamp(lo, hi);
                    out.drag_started = true;
                    out.committed = true;
                }

                // Allocate slider width leaving room for [+] button and unit-suffixed value box on the right
                let avail_w = (ui.available_width() - btn_sz.x - 8.0).max(90.0);
                let prev_slider_w = ui.spacing().slider_width;
                let value_box_w = 88.0_f32;
                ui.spacing_mut().slider_width = (avail_w - value_box_w).max(46.0);

                let domain = self.domain;
                let own_unit = self.suffix.trim().to_owned();
                let decimals = match self.decimals {
                    Some(d) => d,
                    None if self.step >= 1.0 && !self.logarithmic => 1,
                    None => 3,
                };
                let before = *self.val;
                let mut slider = Slider::new(self.val, self.range.clone())
                    .clamping(SliderClamping::Edits)
                    .update_while_editing(false)
                    .logarithmic(self.logarithmic)
                    .smart_aim(!mods.shift)
                    .suffix(self.suffix)
                    .max_decimals(decimals)
                    .custom_parser(move |s| {
                        // Units outside the convertible domains (`kg/s`, `m²`) are accepted as displayed.
                        let s = s.trim();
                        let bare = match domain {
                            UnitDomain::Dimensionless if !own_unit.is_empty() => {
                                s.strip_suffix(own_unit.as_str()).unwrap_or(s)
                            }
                            _ => s,
                        };
                        parse_engineering_expr(bare, domain)
                    });
                if self.decimals.is_some() {
                    slider = slider.fixed_decimals(decimals);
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
                // Leaving the text box without typing re-parses the rounded text; that is not an edit.
                let only_reformatted = !resp.dragged()
                    && before.is_finite()
                    && format!("{before:.decimals$}").parse::<f64>() == Ok(*self.val);
                if resp.changed() && only_reformatted {
                    *self.val = before;
                } else if resp.changed() {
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
                    let notches = take_wheel_notches(ui);
                    if notches != 0.0 {
                        *self.val = (*self.val + notches * eff_step).clamp(lo, hi);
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
                    *self.val = (*self.val + eff_step).clamp(lo, hi);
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

    fn close(raw: &str, domain: UnitDomain, want: f64) {
        let got = parse_engineering_expr(raw, domain);
        assert!(
            got.is_some_and(|v| (v - want).abs() <= 1e-9 * want.abs().max(1.0)),
            "{raw:?} in {domain:?}: got {got:?}, want {want}"
        );
    }

    #[test]
    fn fraction_with_a_unit_is_a_fraction_of_that_unit() {
        close("1/2in", UnitDomain::LengthMm, 12.7);
        close("3/8 in", UnitDomain::LengthM, 0.009_525);
        close("100/2 mW", UnitDomain::PowerW, 0.05);
        close("10mm / 2mm", UnitDomain::LengthMm, 5.0);
        // An inverse length or an area is not a length.
        for bad in ["10 / (2 in)", "2mm * 3mm", "(10 mm) in"] {
            assert_eq!(parse_engineering_expr(bad, UnitDomain::LengthMm), None);
        }
    }

    #[test]
    fn unit_after_a_group_applies_to_that_group_only() {
        close("10 mm + (1.2+0.3) in", UnitDomain::LengthMm, 48.1);
        close("5 + (60+40) mW", UnitDomain::PowerW, 5.1);
        close("2*(60+40) mW", UnitDomain::PowerW, 0.2);
        close("(1.2 + 0.3) in", UnitDomain::LengthMm, 38.1);
    }

    #[test]
    fn micro_sign_variants_and_cjk_unit_glyphs_are_accepted() {
        for raw in ["35 um", "35 \u{00B5}m", "35 \u{03BC}m", "35\u{339B}"] {
            close(raw, UnitDomain::LengthMm, 0.035);
        }
        close("12\u{339C}", UnitDomain::LengthMm, 12.0);
        close("1.5\u{339D}", UnitDomain::LengthMm, 15.0);
        close("2\u{33BE}", UnitDomain::PowerW, 2000.0);
        close("\u{FF11}\u{FF12}\u{FF0E}\u{FF15}", UnitDomain::PowerW, 12.5);
        close("65 \u{00D7} 2 \u{00F7} 4", UnitDomain::PowerW, 32.5);
        close("\u{2212}5", UnitDomain::TempC, -5.0);
        close("1,200 W", UnitDomain::PowerW, 1200.0);
        assert_eq!(parse_engineering_expr("1,5 W", UnitDomain::PowerW), None);
    }

    #[test]
    fn compound_convection_and_contact_units_parse() {
        for raw in [
            "52 W/m2K",
            "52 W/m\u{00B2}K",
            "52 W/m\u{00B2}\u{00B7}K",
            "52 W/(m\u{00B2}\u{00B7}K)",
            "52 W/(m2K)",
        ] {
            close(raw, UnitDomain::ConvectionH, 52.0);
        }
        close("25 mm2K/W", UnitDomain::ContactResMm2, 25.0);
        close("25 mm\u{00B2}\u{00B7}K/W", UnitDomain::ContactResMm2, 25.0);
        close("5e-5 m2K/W", UnitDomain::ContactResMm2, 50.0);
        close("90 km/h", UnitDomain::VelocityMs, 25.0);
        close("100 ft/min", UnitDomain::VelocityMs, 0.508);
    }

    #[test]
    fn temperature_offsets_are_added_as_differences() {
        close("75\u{00B0}C + 10", UnitDomain::TempC, 85.0);
        close("300K - 10", UnitDomain::TempC, 16.85);
        close("20\u{00B0}C + 5\u{00B0}C", UnitDomain::TempC, 25.0);
        close("20\u{00B0}C + 9\u{00B0}F", UnitDomain::TempC, 25.0);
        close("25 + 273.15 K", UnitDomain::TempC, 25.0);
        close("150/2 \u{2103}", UnitDomain::TempC, 75.0);
        close("-40\u{00B0}F", UnitDomain::TempC, -40.0);
        close("65\u{B3C4}", UnitDomain::TempC, 65.0);
        assert_eq!(
            parse_engineering_expr("100 / 5 K / 2 K", UnitDomain::TempC),
            None
        );
    }

    #[test]
    fn hostile_input_is_rejected_without_overflowing_the_stack() {
        let deep = "(".repeat(200_000);
        assert_eq!(parse_engineering_expr(&deep, UnitDomain::PowerW), None);
        let minus = "-".repeat(200_000);
        assert_eq!(parse_engineering_expr(&minus, UnitDomain::PowerW), None);
        for bad in [
            "1e999", "1.2.3", "5 5", "3 +", "NaN", "inf", "\u{00B0}", "*5",
        ] {
            assert_eq!(parse_engineering_expr(bad, UnitDomain::PowerW), None);
        }
    }

    #[test]
    fn showing_an_out_of_range_value_does_not_change_it() {
        // A 500 W body opened in a control whose slider spans 0..=300 W must stay 500 W.
        for start in [500.0_f64, 0.05, 58.333_333] {
            let mut v = start;
            let mut change = SmartChange::default();
            egui::__run_test_ui(|ui| {
                change.merge(
                    SmartParam::new("t", "Q", &mut v, 1.0..=300.0, 5.0, 65.0)
                        .unit(" W", UnitDomain::PowerW)
                        .show(ui, Lang::En),
                );
            });
            assert_eq!(v, start);
            assert!(!change.any(), "{start} reported {change:?}");
        }
    }
}
