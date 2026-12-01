//! High-precision engineering diagrams rendered directly with `egui::Painter`:
//! - Interactive `T-s`, `P-h` (log-P Mollier), `P-v` (log-log), and `h-s` diagrams with Saturation Dome & State Badges
//! - 2nd-Law Component Exergy Destruction Bar Chart
//! - Transient Heating/Cooling Curve & Linear Solver Convergence Residual Plot
//! - Thermal Colorbar Legend Overlay

use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, Ui, Vec2};

use kthermo_core::cycles::CycleResult;
use kthermo_core::fluids::FluidState;
use kthermo_core::solver3d::TransientStepRecord;
use kthermo_core::ColormapKind;

use crate::i18n::Lang;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiagramKind {
    Ts,
    Ph,
    Pv,
    Hs,
}

impl DiagramKind {
    pub const ALL: [Self; 4] = [Self::Ts, Self::Ph, Self::Pv, Self::Hs];

    pub fn label(self, lang: Lang) -> &'static str {
        match self {
            Self::Ts => lang.pick("T-s 선도 (온도-엔트로피)", "T-s Diagram"),
            Self::Ph => lang.pick("P-h 선도 (압력-엔탈피)", "P-h (Mollier) Diagram"),
            Self::Pv => lang.pick("P-v 선도 (압력-비체적)", "P-v Diagram"),
            Self::Hs => lang.pick("h-s 선도 (엔탈피-엔트로피)", "h-s Diagram"),
        }
    }

    fn coords(self, st: &FluidState) -> (f64, f64) {
        match self {
            Self::Ts => (st.s_j_kg_k * 1e-3, st.t_celsius()),
            Self::Ph => (st.h_j_kg * 1e-3, (st.p_kpa().max(0.1)).log10()),
            Self::Pv => (
                (st.v_m3_kg.max(1e-5)).log10(),
                (st.p_kpa().max(0.1)).log10(),
            ),
            Self::Hs => (st.s_j_kg_k * 1e-3, st.h_j_kg * 1e-3),
        }
    }

    fn axis_titles(self, lang: Lang) -> (&'static str, &'static str) {
        match self {
            Self::Ts => (
                lang.pick("비엔트로피 s [kJ/(kg·K)]", "Entropy s [kJ/(kg·K)]"),
                lang.pick("온도 T [°C]", "Temperature T [°C]"),
            ),
            Self::Ph => (
                lang.pick("비엔탈피 h [kJ/kg]", "Enthalpy h [kJ/kg]"),
                lang.pick("압력 P [kPa, 로그 스케일]", "Pressure P [kPa, log]"),
            ),
            Self::Pv => (
                lang.pick(
                    "비체적 log₁₀(v) [m³/kg]",
                    "Specific Volume log₁₀(v) [m³/kg]",
                ),
                lang.pick("압력 P [kPa, 로그 스케일]", "Pressure P [kPa, log]"),
            ),
            Self::Hs => (
                lang.pick("비엔트로피 s [kJ/(kg·K)]", "Entropy s [kJ/(kg·K)]"),
                lang.pick("비엔탈피 h [kJ/kg]", "Enthalpy h [kJ/kg]"),
            ),
        }
    }
}

pub fn draw_cycle_diagram(ui: &mut Ui, cycle: &CycleResult, kind: DiagramKind, lang: Lang) {
    let avail = ui.available_size();
    let desired = Vec2::new(avail.x.max(260.0), avail.y.clamp(250.0, 440.0));
    let (resp, painter) = ui.allocate_painter(desired, Sense::hover());
    let rect = resp.rect;

    painter.rect_filled(rect, 8.0, Color32::from_rgb(15, 19, 28));
    painter.rect_stroke(
        rect,
        8.0,
        Stroke::new(1.0, Color32::from_rgb(44, 54, 74)),
        egui::StrokeKind::Inside,
    );

    let pad_l = 62.0;
    let pad_r = 22.0;
    let pad_t = 22.0;
    let pad_b = 40.0;
    let plot = Rect::from_min_max(
        Pos2::new(rect.left() + pad_l, rect.top() + pad_t),
        Pos2::new(rect.right() - pad_r, rect.bottom() - pad_b),
    );
    if plot.width() < 40.0 || plot.height() < 40.0 {
        return;
    }

    // Gather bounds across cycle legs & states (plus relevant portion of saturation dome)
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;

    for leg in &cycle.legs {
        for st in &leg.points {
            let (x, y) = kind.coords(st);
            if x.is_finite() && y.is_finite() {
                x_min = x_min.min(x);
                x_max = x_max.max(x);
                y_min = y_min.min(y);
                y_max = y_max.max(y);
            }
        }
    }
    for sp in &cycle.states {
        let (x, y) = kind.coords(&sp.state);
        if x.is_finite() && y.is_finite() {
            x_min = x_min.min(x);
            x_max = x_max.max(x);
            y_min = y_min.min(y);
            y_max = y_max.max(y);
        }
    }
    if !cycle.dome_liquid.is_empty() {
        for st in cycle.dome_liquid.iter().chain(cycle.dome_vapor.iter()) {
            let (x, y) = kind.coords(st);
            if x.is_finite() && y.is_finite() {
                x_min = x_min.min(x);
                x_max = x_max.max(x);
                y_min = y_min.min(y);
                y_max = y_max.max(y);
            }
        }
    }
    if !x_min.is_finite() || (x_max - x_min).abs() < 1e-6 {
        x_min = 0.0;
        x_max = 10.0;
    }
    if !y_min.is_finite() || (y_max - y_min).abs() < 1e-6 {
        y_min = 0.0;
        y_max = 500.0;
    }
    let dx = (x_max - x_min) * 0.09;
    let dy = (y_max - y_min) * 0.11;
    let (x0, x1) = (x_min - dx, x_max + dx);
    let (y0, y1) = (y_min - dy, y_max + dy);

    let to_screen = |x: f64, y: f64| -> Pos2 {
        let fx = ((x - x0) / (x1 - x0).max(1e-9)) as f32;
        let fy = ((y - y0) / (y1 - y0).max(1e-9)) as f32;
        Pos2::new(
            plot.left() + fx * plot.width(),
            plot.bottom() - fy * plot.height(),
        )
    };

    // Grid lines & numeric ticks
    let grid_stroke = Stroke::new(1.0, Color32::from_rgb(30, 38, 52));
    let label_col = Color32::from_rgb(155, 168, 190);
    for i in 0..=5 {
        let f = i as f64 / 5.0;
        let xv = x0 + f * (x1 - x0);
        let sx = plot.left() + (f as f32) * plot.width();
        painter.line_segment(
            [Pos2::new(sx, plot.top()), Pos2::new(sx, plot.bottom())],
            grid_stroke,
        );
        painter.text(
            Pos2::new(sx, plot.bottom() + 6.0),
            Align2::CENTER_TOP,
            format!("{xv:.2}"),
            FontId::monospace(11.0),
            label_col,
        );

        let yv = y0 + f * (y1 - y0);
        let sy = plot.bottom() - (f as f32) * plot.height();
        painter.line_segment(
            [Pos2::new(plot.left(), sy), Pos2::new(plot.right(), sy)],
            grid_stroke,
        );
        let y_txt = if matches!(kind, DiagramKind::Ph | DiagramKind::Pv) {
            let p_kpa = 10_f64.powf(yv);
            if p_kpa >= 1000.0 {
                format!("{:.1}M", p_kpa * 1e-3)
            } else {
                format!("{p_kpa:.0}")
            }
        } else {
            format!("{yv:.0}")
        };
        painter.text(
            Pos2::new(plot.left() - 6.0, sy),
            Align2::RIGHT_CENTER,
            y_txt,
            FontId::monospace(11.0),
            label_col,
        );
    }

    let clip = painter.with_clip_rect(plot);

    // 1. Saturation dome (liquid blue, vapor coral-orange)
    if cycle.dome_liquid.len() >= 2 && cycle.dome_vapor.len() >= 2 {
        let liq_pts: Vec<Pos2> = cycle
            .dome_liquid
            .iter()
            .map(|s| {
                let (x, y) = kind.coords(s);
                to_screen(x, y)
            })
            .collect();
        let mut vap_pts: Vec<Pos2> = cycle
            .dome_vapor
            .iter()
            .map(|s| {
                let (x, y) = kind.coords(s);
                to_screen(x, y)
            })
            .collect();
        clip.add(egui::Shape::line(
            liq_pts.clone(),
            Stroke::new(2.0, Color32::from_rgb(72, 164, 248)),
        ));
        clip.add(egui::Shape::line(
            vap_pts.clone(),
            Stroke::new(2.0, Color32::from_rgb(245, 130, 88)),
        ));
        if let (Some(&l_top), Some(&v_top)) = (liq_pts.last(), vap_pts.last()) {
            clip.line_segment(
                [l_top, v_top],
                Stroke::new(1.8, Color32::from_rgb(185, 155, 245)),
            );
            let crit = Pos2::new(0.5 * (l_top.x + v_top.x), 0.5 * (l_top.y + v_top.y));
            clip.circle_filled(crit, 4.0, Color32::from_rgb(220, 190, 255));
        }
        vap_pts.clear();
    }

    // 2. Ideal reference paths (subtle dashed segments) & Actual cycle process paths
    for leg in &cycle.legs {
        if leg.ideal_points.len() >= 2 {
            for w in leg.ideal_points.windows(2) {
                let (xa, ya) = kind.coords(&w[0]);
                let (xb, yb) = kind.coords(&w[1]);
                clip.line_segment(
                    [to_screen(xa, ya), to_screen(xb, yb)],
                    Stroke::new(1.3, Color32::from_rgba_unmultiplied(150, 210, 255, 95)),
                );
            }
        }
        if leg.points.len() >= 2 {
            let pts: Vec<Pos2> = leg
                .points
                .iter()
                .map(|s| {
                    let (x, y) = kind.coords(s);
                    to_screen(x, y)
                })
                .collect();
            clip.add(egui::Shape::line(
                pts,
                Stroke::new(2.8, Color32::from_rgb(255, 196, 66)),
            ));
        }
    }

    // 3. Numbered state points + hover tooltip
    let pointer = resp.hover_pos();
    let mut hovered_state: Option<&kthermo_core::cycles::CycleStatePoint> = None;

    for sp in &cycle.states {
        let (x, y) = kind.coords(&sp.state);
        let pos = to_screen(x, y);
        clip.circle_filled(pos, 7.5, Color32::from_rgb(24, 32, 48));
        clip.circle_stroke(pos, 7.5, Stroke::new(2.2, Color32::from_rgb(94, 234, 212)));
        clip.text(
            pos,
            Align2::CENTER_CENTER,
            format!("{}", sp.index),
            FontId::monospace(10.5),
            Color32::WHITE,
        );
        if let Some(mp) = pointer {
            if mp.distance(pos) < 15.0 {
                hovered_state = Some(sp);
            }
        }
    }

    let (x_title, y_title) = kind.axis_titles(lang);
    painter.text(
        Pos2::new(plot.center().x, rect.bottom() - 8.0),
        Align2::CENTER_BOTTOM,
        x_title,
        FontId::proportional(12.0),
        Color32::from_rgb(190, 202, 222),
    );
    painter.text(
        Pos2::new(rect.left() + 10.0, rect.top() + 6.0),
        Align2::LEFT_TOP,
        y_title,
        FontId::proportional(12.0),
        Color32::from_rgb(190, 202, 222),
    );

    if let Some(sp) = hovered_state {
        let st = &sp.state;
        let tip = format!(
            "{}\nT = {:.2} °C ({:.2} K)\nP = {:.1} kPa ({:.3} bar)\nh = {:.2} kJ/kg | s = {:.4} kJ/(kg·K)\n{}",
            lang.pick(&sp.name_ko, &sp.name_en),
            st.t_celsius(),
            st.t_k,
            st.p_kpa(),
            st.p_bar(),
            st.h_j_kg * 1e-3,
            st.s_j_kg_k * 1e-3,
            st.quality
                .map(|q| format!("Quality x = {:.3}", q))
                .unwrap_or_else(|| lang.pick(st.phase.label_ko(), st.phase.label_en()).to_string())
        );
        egui::Tooltip::always_open(
            ui.ctx().clone(),
            ui.layer_id(),
            egui::Id::new(("cycle_tip", sp.index)),
            egui::PopupAnchor::Pointer,
        )
        .show(|ui| {
            ui.label(tip);
        });
    }
}

/// Draws a horizontal bar chart of component 2nd-Law Exergy Destruction [kW].
pub fn draw_exergy_bars(ui: &mut Ui, cycle: &CycleResult, lang: Lang) {
    let max_ex = cycle
        .components
        .iter()
        .map(|c| c.exergy_destruction_w)
        .fold(1.0_f64, f64::max);

    for comp in &cycle.components {
        let frac = (comp.exergy_destruction_w / max_ex).clamp(0.0, 1.0) as f32;
        let pct_total = if cycle.total_exergy_destruction_w > 1.0 {
            100.0 * comp.exergy_destruction_w / cycle.total_exergy_destruction_w
        } else {
            0.0
        };
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(lang.pick(&comp.name_ko, &comp.name_en))
                    .size(12.5)
                    .color(Color32::from_rgb(215, 222, 236)),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.monospace(format!(
                    "{:.2} kW ({:.1}%)",
                    comp.exergy_destruction_w * 1e-3,
                    pct_total
                ));
            });
        });
        let (bar_rect, _) =
            ui.allocate_exact_size(Vec2::new(ui.available_width(), 9.0), Sense::hover());
        ui.painter()
            .rect_filled(bar_rect, 4.0, Color32::from_rgb(28, 34, 48));
        let mut fill = bar_rect;
        fill.set_width((bar_rect.width() * frac).max(3.0));
        ui.painter()
            .rect_filled(fill, 4.0, Color32::from_rgb(244, 114, 78));
        ui.add_space(3.0);
    }
}

/// Draws transient `T_max(t)` and `T_mean(t)` curves when transient frames exist.
pub fn draw_transient_curve(ui: &mut Ui, frames: &[TransientStepRecord], lang: Lang) {
    if frames.len() < 2 {
        return;
    }
    let desired = Vec2::new(ui.available_width().max(180.0), 135.0);
    let (resp, painter) = ui.allocate_painter(desired, Sense::hover());
    let r = resp.rect;
    painter.rect_filled(r, 6.0, Color32::from_rgb(16, 20, 30));
    let plot = r.shrink2(Vec2::new(38.0, 20.0));
    let t_end = frames.last().map(|f| f.time_s).unwrap_or(1.0).max(0.1);
    let c_min = frames
        .iter()
        .map(|f| f.t_min_k - 273.15)
        .fold(f64::INFINITY, f64::min)
        - 1.0;
    let c_max = frames
        .iter()
        .map(|f| f.t_max_k - 273.15)
        .fold(f64::NEG_INFINITY, f64::max)
        + 1.0;

    let map = |time_s: f64, c: f64| -> Pos2 {
        let fx = (time_s / t_end) as f32;
        let fy = ((c - c_min) / (c_max - c_min).max(0.5)) as f32;
        Pos2::new(
            plot.left() + fx * plot.width(),
            plot.bottom() - fy * plot.height(),
        )
    };
    let max_pts: Vec<Pos2> = frames
        .iter()
        .map(|f| map(f.time_s, f.t_max_k - 273.15))
        .collect();
    let mean_pts: Vec<Pos2> = frames
        .iter()
        .map(|f| map(f.time_s, f.t_mean_k - 273.15))
        .collect();
    painter.add(egui::Shape::line(
        max_pts,
        Stroke::new(2.2, Color32::from_rgb(252, 110, 75)),
    ));
    painter.add(egui::Shape::line(
        mean_pts,
        Stroke::new(1.8, Color32::from_rgb(88, 196, 252)),
    ));
    painter.text(
        Pos2::new(plot.left(), r.top() + 3.0),
        Align2::LEFT_TOP,
        format!(
            "{} ({:.1}°C → {:.1}°C)",
            lang.pick("시간별 최고/평균 온도 변화", "Transient T_max / T_mean"),
            c_min + 1.0,
            c_max - 1.0
        ),
        FontId::proportional(11.0),
        Color32::from_rgb(185, 198, 218),
    );
}

/// Draws a vertical scientific colorbar legend on top of the 3D viewport.
pub fn draw_colorbar_overlay(
    painter: &egui::Painter,
    viewport_rect: Rect,
    colormap: ColormapKind,
    min_val: f32,
    max_val: f32,
    unit: &str,
) {
    let bar_w = 15.0;
    let bar_h = (viewport_rect.height() * 0.48).clamp(110.0, 240.0);
    let right = viewport_rect.right() - 18.0;
    let top = viewport_rect.top() + 48.0;
    let panel = Rect::from_min_max(
        Pos2::new(right - 78.0, top - 14.0),
        Pos2::new(right + 6.0, top + bar_h + 14.0),
    );
    painter.rect_filled(panel, 7.0, Color32::from_rgba_unmultiplied(12, 16, 24, 210));

    let bar = Rect::from_min_size(Pos2::new(right - bar_w, top), Vec2::new(bar_w, bar_h));
    let steps = 36;
    let step_h = bar_h / steps as f32;
    for i in 0..steps {
        let t = 1.0 - (i as f32 + 0.5) / steps as f32;
        let [r, g, b] = colormap.sample(t);
        let seg = Rect::from_min_size(
            Pos2::new(bar.left(), bar.top() + i as f32 * step_h),
            Vec2::new(bar_w, step_h + 0.8),
        );
        painter.rect_filled(
            seg,
            0.0,
            Color32::from_rgb((r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8),
        );
    }
    painter.rect_stroke(
        bar,
        2.0,
        Stroke::new(1.0, Color32::from_rgb(170, 180, 200)),
        egui::StrokeKind::Inside,
    );

    for k in 0..=4 {
        let frac = k as f32 / 4.0;
        let val = max_val - frac * (max_val - min_val);
        let y = bar.top() + frac * bar_h;
        painter.text(
            Pos2::new(bar.left() - 6.0, y),
            Align2::RIGHT_CENTER,
            format!("{val:.1}{unit}"),
            FontId::monospace(10.8),
            Color32::from_rgb(232, 238, 248),
        );
    }
}
