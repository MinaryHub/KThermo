//! KThermo design system: shared color tokens, typography scale, egui `Visuals`/`Spacing`
//! theme, and small reusable UI building blocks (cards, section headers, pills, tabs).
//!
//! Keeping every panel on the same tokens gives the desktop & mobile UI one consistent,
//! calm "engineering console" look and makes future restyling a one-file change.

use egui::{
    Color32, CornerRadius, FontFamily, FontId, Margin, RichText, Shadow, Stroke, TextStyle, Ui,
    Vec2,
};

// ---------------------------------------------------------------------------
// Color tokens (dark slate surfaces · sky-blue interaction accent · warm brand orange)
// ---------------------------------------------------------------------------

/// Deepest background (text inputs, plot canvases, 3D viewport letterbox).
pub const BG_DEEP: Color32 = Color32::from_rgb(10, 13, 20);
/// Application background behind panels.
pub const BG_APP: Color32 = Color32::from_rgb(14, 18, 27);
/// Side / central panel fill.
pub const BG_PANEL: Color32 = Color32::from_rgb(17, 22, 32);
/// Raised surface (cards, grouped sections).
pub const BG_SURFACE: Color32 = Color32::from_rgb(22, 28, 41);
/// Elevated surface (windows, popups, menus).
pub const BG_ELEVATED: Color32 = Color32::from_rgb(26, 33, 48);
/// Top app bar & bottom status bar.
pub const BG_BAR: Color32 = Color32::from_rgb(12, 16, 25);
/// Inactive control fill (buttons, checkbox boxes).
pub const BG_CONTROL: Color32 = Color32::from_rgb(30, 38, 55);
/// Hovered control fill.
pub const BG_CONTROL_HOVER: Color32 = Color32::from_rgb(42, 54, 77);

/// Subtle 1px separators & card borders.
pub const BORDER: Color32 = Color32::from_rgb(38, 48, 67);
/// Stronger border (windows, focused groups).
pub const BORDER_STRONG: Color32 = Color32::from_rgb(56, 70, 96);

/// Primary text.
pub const TEXT: Color32 = Color32::from_rgb(226, 232, 240);
/// Secondary text (labels).
pub const TEXT_DIM: Color32 = Color32::from_rgb(190, 200, 216);
/// Muted helper text, units, captions.
pub const TEXT_MUTED: Color32 = Color32::from_rgb(148, 163, 184);
/// Faint text (disabled hints, tick labels on dark).
pub const TEXT_FAINT: Color32 = Color32::from_rgb(100, 116, 139);

/// Interaction accent (selected tabs, active toggles).
pub const ACCENT: Color32 = Color32::from_rgb(38, 102, 168);
/// Bright accent for highlights, focus rings, links.
pub const ACCENT_BRIGHT: Color32 = Color32::from_rgb(56, 189, 248);
/// Soft accent text on dark backgrounds.
pub const ACCENT_SOFT: Color32 = Color32::from_rgb(186, 230, 253);
/// Brand flame orange (logo, primary "Solve" action).
pub const BRAND: Color32 = Color32::from_rgb(255, 168, 76);
/// Strong brand fill for primary call-to-action buttons.
pub const BRAND_STRONG: Color32 = Color32::from_rgb(222, 102, 40);

pub const SUCCESS: Color32 = Color32::from_rgb(74, 222, 128);
pub const WARNING: Color32 = Color32::from_rgb(251, 191, 36);
pub const DANGER: Color32 = Color32::from_rgb(248, 113, 113);
pub const INFO: Color32 = Color32::from_rgb(125, 211, 252);

// Corner radii (px)
pub const RADIUS_SM: u8 = 5;
pub const RADIUS_MD: u8 = 7;
pub const RADIUS_LG: u8 = 10;

/// Applies the KThermo dark theme (visuals, typography scale & spacing) to the context.
pub fn apply_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style_of(egui::Theme::Dark)).clone();
    let mut v = egui::Visuals::dark();

    v.panel_fill = BG_PANEL;
    v.window_fill = BG_ELEVATED;
    v.window_stroke = Stroke::new(1.0, BORDER_STRONG);
    v.window_corner_radius = CornerRadius::same(RADIUS_LG);
    v.menu_corner_radius = CornerRadius::same(RADIUS_MD);
    v.window_shadow = Shadow {
        offset: [0, 10],
        blur: 28,
        spread: 0,
        color: Color32::from_black_alpha(120),
    };
    v.popup_shadow = Shadow {
        offset: [0, 6],
        blur: 16,
        spread: 0,
        color: Color32::from_black_alpha(110),
    };
    v.extreme_bg_color = BG_DEEP;
    v.faint_bg_color = Color32::from_rgb(20, 26, 38);
    v.code_bg_color = Color32::from_rgb(20, 26, 38);
    v.hyperlink_color = Color32::from_rgb(96, 185, 255);
    v.warn_fg_color = WARNING;
    v.error_fg_color = DANGER;
    v.selection.bg_fill = Color32::from_rgb(36, 96, 160);
    v.selection.stroke = Stroke::new(1.0, ACCENT_SOFT);
    v.slider_trailing_fill = true;
    v.collapsing_header_frame = true;
    v.striped = true;
    v.interact_cursor = if cfg!(target_os = "android") {
        None
    } else {
        Some(egui::CursorIcon::PointingHand)
    };

    let r = CornerRadius::same(RADIUS_SM);
    let w = &mut v.widgets;
    w.noninteractive.bg_fill = BG_SURFACE;
    w.noninteractive.weak_bg_fill = BG_SURFACE;
    w.noninteractive.bg_stroke = Stroke::new(1.0, BORDER);
    w.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_DIM);
    w.noninteractive.corner_radius = r;

    w.inactive.bg_fill = BG_CONTROL;
    w.inactive.weak_bg_fill = BG_CONTROL;
    w.inactive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(44, 55, 76));
    w.inactive.fg_stroke = Stroke::new(1.0, TEXT);
    w.inactive.corner_radius = r;

    w.hovered.bg_fill = BG_CONTROL_HOVER;
    w.hovered.weak_bg_fill = BG_CONTROL_HOVER;
    w.hovered.bg_stroke = Stroke::new(1.0, Color32::from_rgb(88, 132, 186));
    w.hovered.fg_stroke = Stroke::new(1.5, Color32::WHITE);
    w.hovered.corner_radius = r;
    w.hovered.expansion = 1.0;

    w.active.bg_fill = Color32::from_rgb(46, 104, 178);
    w.active.weak_bg_fill = Color32::from_rgb(46, 104, 178);
    w.active.bg_stroke = Stroke::new(1.0, ACCENT_BRIGHT);
    w.active.fg_stroke = Stroke::new(2.0, Color32::WHITE);
    w.active.corner_radius = r;
    w.active.expansion = 1.0;

    w.open.bg_fill = BG_CONTROL_HOVER;
    w.open.weak_bg_fill = Color32::from_rgb(34, 44, 64);
    w.open.bg_stroke = Stroke::new(1.0, BORDER_STRONG);
    w.open.fg_stroke = Stroke::new(1.0, TEXT);
    w.open.corner_radius = r;

    style.visuals = v;

    // Typography scale (Pretendard proportional + IBM Plex Mono)
    style.text_styles = [
        (
            TextStyle::Small,
            FontId::new(11.0, FontFamily::Proportional),
        ),
        (TextStyle::Body, FontId::new(13.0, FontFamily::Proportional)),
        (
            TextStyle::Button,
            FontId::new(13.0, FontFamily::Proportional),
        ),
        (
            TextStyle::Heading,
            FontId::new(16.5, FontFamily::Proportional),
        ),
        (
            TextStyle::Monospace,
            FontId::new(12.0, FontFamily::Monospace),
        ),
    ]
    .into();

    // Spacing rhythm (4px grid)
    let s = &mut style.spacing;
    s.item_spacing = Vec2::new(8.0, 6.0);
    s.button_padding = Vec2::new(10.0, 5.0);
    s.window_margin = Margin::same(12);
    s.menu_margin = Margin::same(8);
    s.indent = 16.0;
    s.slider_rail_height = 6.0;
    s.combo_height = 320.0;
    s.tooltip_width = 360.0;
    s.scroll = egui::style::ScrollStyle::thin();
    s.scroll.bar_width = 8.0;

    ctx.set_style_of(egui::Theme::Dark, style);
    ctx.set_theme(egui::ThemePreference::Dark);
}

/// Card / grouped-section frame used throughout inspectors and dashboards.
pub fn card_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(BG_SURFACE)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(CornerRadius::same(RADIUS_MD + 1))
        .inner_margin(Margin::same(12))
}

/// Compact inline frame for status strips / toolbars.
pub fn strip_frame(fill: Color32, stroke: Color32) -> egui::Frame {
    egui::Frame::NONE
        .fill(fill)
        .stroke(Stroke::new(1.0, stroke))
        .corner_radius(CornerRadius::same(RADIUS_MD))
        .inner_margin(Margin::symmetric(9, 6))
}

/// Section header with a colored accent bar, title and optional muted subtitle.
pub fn section_header(ui: &mut Ui, title: &str, subtitle: Option<&str>, accent: Color32) {
    ui.add_space(2.0);
    ui.horizontal(|ui| {
        let h = 18.0;
        let (rect, _) = ui.allocate_exact_size(Vec2::new(4.0, h), egui::Sense::hover());
        ui.painter()
            .rect_filled(rect, CornerRadius::same(2), accent);
        ui.label(RichText::new(title).size(14.5).strong().color(TEXT));
    });
    if let Some(sub) = subtitle {
        ui.label(RichText::new(sub).size(11.0).color(TEXT_MUTED));
    }
    ui.add_space(2.0);
}

/// Pill-shaped tab button. Returns the click response.
pub fn tab_button(ui: &mut Ui, selected: bool, text: impl Into<String>) -> egui::Response {
    let text = text.into();
    let (fg, fill, stroke) = if selected {
        (Color32::WHITE, ACCENT, Stroke::new(1.0, ACCENT_BRIGHT))
    } else {
        (TEXT_DIM, Color32::TRANSPARENT, Stroke::NONE)
    };
    ui.add(
        egui::Button::new(RichText::new(text).size(13.0).strong().color(fg))
            .fill(fill)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(RADIUS_MD)),
    )
}

/// Filled primary call-to-action button (e.g. "Solve").
pub fn primary_button(text: impl Into<String>) -> egui::Button<'static> {
    egui::Button::new(RichText::new(text.into()).strong().color(Color32::WHITE))
        .fill(BRAND_STRONG)
        .stroke(Stroke::new(1.0, Color32::from_rgb(255, 150, 90)))
        .corner_radius(CornerRadius::same(RADIUS_SM))
}

/// Small rounded status badge.
pub fn pill(ui: &mut Ui, text: impl Into<String>, fg: Color32, bg: Color32) -> egui::Response {
    egui::Frame::NONE
        .fill(bg)
        .corner_radius(CornerRadius::same(RADIUS_LG))
        .inner_margin(Margin::symmetric(8, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(text.into()).size(11.0).strong().color(fg));
        })
        .response
}

/// Color used for a status line, derived from its text (errors/warnings vs. normal).
pub fn status_color(text: &str) -> Color32 {
    let lower = text.to_ascii_lowercase();
    if text.contains("오류")
        || text.contains("실패")
        || lower.contains("error")
        || lower.contains("failed")
    {
        DANGER
    } else if text.contains("경고") || text.contains("주의") || lower.contains("warning") {
        Color32::from_rgb(251, 146, 60)
    } else {
        Color32::from_rgb(110, 231, 183)
    }
}

/// Formats a scalar compactly for legends/ticks (e.g. `12.3k`, `1.25M`, `0.042`).
pub fn format_compact(v: f32) -> String {
    let a = v.abs();
    if !v.is_finite() {
        "-".into()
    } else if a >= 1.0e6 {
        format!("{:.2}M", v / 1.0e6)
    } else if a >= 1.0e4 {
        format!("{:.1}k", v / 1.0e3)
    } else if a >= 100.0 {
        format!("{v:.0}")
    } else if a >= 10.0 {
        format!("{v:.1}")
    } else if a >= 0.1 || a == 0.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.3}")
    }
}

/// "Nice" axis ticks (1/2/5 × 10ⁿ steps) covering `[lo, hi]` with roughly `target` divisions.
pub fn nice_ticks(lo: f64, hi: f64, target: usize) -> Vec<f64> {
    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
        return vec![lo];
    }
    let span = hi - lo;
    let raw = span / target.max(1) as f64;
    let mag = 10f64.powf(raw.log10().floor());
    let norm = raw / mag;
    let step = if norm < 1.5 {
        1.0
    } else if norm < 3.0 {
        2.0
    } else if norm < 7.0 {
        5.0
    } else {
        10.0
    } * mag;
    let start = (lo / step).ceil() * step;
    let mut out = Vec::new();
    let mut t = start;
    let mut guard = 0;
    while t <= hi + step * 1e-6 && guard < 64 {
        // Avoid printing "-0"
        out.push(if t.abs() < step * 1e-9 { 0.0 } else { t });
        t += step;
        guard += 1;
    }
    out
}

/// Decimal places appropriate for a tick step.
pub fn tick_decimals(ticks: &[f64]) -> usize {
    if ticks.len() < 2 {
        return 1;
    }
    let step = (ticks[1] - ticks[0]).abs();
    if step >= 1.0 {
        0
    } else if step >= 0.1 {
        1
    } else if step >= 0.01 {
        2
    } else {
        3
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nice_ticks_are_round_and_cover_range() {
        let t = nice_ticks(0.0, 97.0, 5);
        assert_eq!(t.first().copied(), Some(0.0));
        assert!(t.iter().all(|v| (v / 20.0).fract().abs() < 1e-9));
        assert!(*t.last().unwrap() <= 97.0);
        let t2 = nice_ticks(23.4, 24.1, 5);
        assert!(t2.len() >= 3 && t2.len() <= 10);
        assert_eq!(tick_decimals(&t2), 1);
    }

    #[test]
    fn nice_ticks_degenerate_inputs_do_not_loop() {
        assert_eq!(nice_ticks(5.0, 5.0, 5), vec![5.0]);
        assert_eq!(nice_ticks(f64::NAN, 1.0, 5).len(), 1);
        assert!(nice_ticks(-1e9, 1e9, 6).len() < 64);
    }

    #[test]
    fn compact_formatting() {
        assert_eq!(format_compact(125_000.0), "125.0k");
        assert_eq!(format_compact(2_500_000.0), "2.50M");
        assert_eq!(format_compact(45.26), "45.3");
        assert_eq!(format_compact(f32::NAN), "-");
    }

    #[test]
    fn status_color_flags_errors() {
        assert_eq!(status_color("3D 해석 오류: x"), DANGER);
        assert_eq!(status_color("Export failed"), DANGER);
        assert_ne!(status_color("준비 완료"), DANGER);
    }
}
