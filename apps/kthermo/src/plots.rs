//! High-precision engineering diagrams rendered directly with `egui::Painter`:
//! - Interactive `T-s`, `P-h` (log-P Mollier), `P-v` (log-log), and `h-s` diagrams with Saturation Dome & State Badges
//! - 2nd-Law Component Exergy Destruction Bar Chart
//! - Transient Heating/Cooling Curve & Linear Solver Convergence Residual Plot
//! - Thermal Colorbar Legend Overlay

use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, Ui, Vec2};

use kthermo_core::cycles::{CycleResult, CycleSweepResult};
use kthermo_core::doe::DoeMatrixResult;
use kthermo_core::fluids::FluidState;
use kthermo_core::jedec::JedecThermalMetrics;
use kthermo_core::psychrometrics::{psychro_rh_curve, HvacCoilResult};
use kthermo_core::solver3d::{AuditVerdict, LineProfilePoint, TransientStepRecord};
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
    let pad_t = 30.0;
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

    // Grid lines & "nice" rounded numeric ticks (decades on log-pressure axes)
    let grid_stroke = Stroke::new(1.0, Color32::from_rgb(30, 38, 52));
    let label_col = Color32::from_rgb(155, 168, 190);
    let x_ticks = crate::theme::nice_ticks(x0, x1, 6);
    let x_dec = crate::theme::tick_decimals(&x_ticks);
    for &xv in &x_ticks {
        let sx = to_screen(xv, y0).x;
        painter.line_segment(
            [Pos2::new(sx, plot.top()), Pos2::new(sx, plot.bottom())],
            grid_stroke,
        );
        let txt = format!("{xv:.x_dec$}");
        painter.text(
            Pos2::new(sx, plot.bottom() + 6.0),
            Align2::CENTER_TOP,
            txt,
            FontId::monospace(10.5),
            label_col,
        );
    }
    let log_y = matches!(kind, DiagramKind::Ph | DiagramKind::Pv);
    let y_ticks = if log_y {
        // log10(kPa) axis: label 1-2-5 per decade when the range is narrow, decades otherwise
        let mut t = Vec::new();
        let d0 = y0.floor() as i32;
        let d1 = y1.ceil() as i32;
        let subs: &[f64] = if d1 - d0 <= 3 {
            &[1.0, 2.0, 5.0]
        } else {
            &[1.0]
        };
        for d in d0..=d1 {
            for m in subs {
                let v = (m * 10_f64.powi(d)).log10();
                if v >= y0 && v <= y1 {
                    t.push(v);
                }
            }
        }
        t
    } else {
        crate::theme::nice_ticks(y0, y1, 6)
    };
    let y_dec = crate::theme::tick_decimals(&y_ticks);
    for &yv in &y_ticks {
        let sy = to_screen(x0, yv).y;
        painter.line_segment(
            [Pos2::new(plot.left(), sy), Pos2::new(plot.right(), sy)],
            grid_stroke,
        );
        let y_txt = if log_y {
            let p_kpa = 10_f64.powf(yv);
            if p_kpa >= 1000.0 {
                format!("{}M", crate::theme::format_compact((p_kpa * 1e-3) as f32))
            } else if p_kpa >= 1.0 {
                format!("{p_kpa:.0}")
            } else {
                format!("{p_kpa:.2}")
            }
        } else {
            format!("{yv:.y_dec$}")
        };
        painter.text(
            Pos2::new(plot.left() - 6.0, sy),
            Align2::RIGHT_CENTER,
            y_txt,
            FontId::monospace(10.5),
            label_col,
        );
    }
    painter.rect_stroke(
        plot,
        0.0,
        Stroke::new(1.0, Color32::from_rgb(52, 64, 86)),
        egui::StrokeKind::Outside,
    );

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

/// Draws transient `T_max(t)` and `T_mean(t)` curves (with time/temperature ticks and a legend)
/// when transient frames exist, plus an optional probe `T(t)` series (`probe_c`, one value per
/// frame) and a playback cursor at `cursor_t`. Clicking / dragging on the plot returns the
/// simulated time to scrub to.
pub fn draw_transient_curve(
    ui: &mut Ui,
    frames: &[TransientStepRecord],
    lang: Lang,
    cursor_t: Option<f64>,
    probe_c: Option<&[f64]>,
) -> Option<f64> {
    if frames.len() < 2 {
        return None;
    }
    let desired = Vec2::new(ui.available_width().max(180.0), 150.0);
    let (resp, painter) = ui.allocate_painter(desired, Sense::click_and_drag());
    let r = resp.rect;
    painter.rect_filled(r, 6.0, Color32::from_rgb(14, 18, 28));
    painter.rect_stroke(
        r,
        6.0,
        Stroke::new(1.0, Color32::from_rgb(40, 50, 68)),
        egui::StrokeKind::Inside,
    );
    let plot = Rect::from_min_max(
        Pos2::new(r.left() + 40.0, r.top() + 22.0),
        Pos2::new(r.right() - 10.0, r.bottom() - 20.0),
    );
    if plot.width() < 30.0 || plot.height() < 30.0 {
        return None;
    }
    let t_end = frames
        .last()
        .map(|f| f.time_s)
        .filter(|t| t.is_finite())
        .unwrap_or(1.0)
        .max(0.1);
    let finite_c = |k: f64| (k - 273.15).is_finite().then_some(k - 273.15);
    let c_min_raw = frames
        .iter()
        .filter_map(|f| finite_c(f.t_min_k))
        .fold(f64::INFINITY, f64::min);
    let c_max_raw = frames
        .iter()
        .filter_map(|f| finite_c(f.t_max_k))
        .fold(f64::NEG_INFINITY, f64::max);
    if !c_min_raw.is_finite() || !c_max_raw.is_finite() {
        return None;
    }
    let probe_c = probe_c.filter(|p| p.len() == frames.len());
    let (c_min_raw, c_max_raw) = probe_c
        .into_iter()
        .flatten()
        .filter(|c| c.is_finite())
        .fold((c_min_raw, c_max_raw), |(lo, hi), &c| {
            (lo.min(c), hi.max(c))
        });
    let pad = ((c_max_raw - c_min_raw) * 0.08).max(0.5);
    let (c_min, c_max) = (c_min_raw - pad, c_max_raw + pad);

    let map = |time_s: f64, c: f64| -> Pos2 {
        let fx = (time_s / t_end) as f32;
        let fy = ((c - c_min) / (c_max - c_min).max(0.5)) as f32;
        Pos2::new(
            plot.left() + fx * plot.width(),
            plot.bottom() - fy * plot.height(),
        )
    };

    let grid = Stroke::new(1.0, Color32::from_rgb(30, 38, 52));
    let tick_col = Color32::from_rgb(140, 154, 178);
    let yt = crate::theme::nice_ticks(c_min, c_max, 4);
    let yd = crate::theme::tick_decimals(&yt);
    for &c in &yt {
        let y = map(0.0, c).y;
        painter.line_segment(
            [Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)],
            grid,
        );
        painter.text(
            Pos2::new(plot.left() - 5.0, y),
            Align2::RIGHT_CENTER,
            format!("{c:.yd$}"),
            FontId::monospace(9.5),
            tick_col,
        );
    }
    let xt = crate::theme::nice_ticks(0.0, t_end, 5);
    let xd = crate::theme::tick_decimals(&xt);
    for &t in &xt {
        let x = map(t, c_min).x;
        painter.line_segment(
            [Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())],
            grid,
        );
        painter.text(
            Pos2::new(x, plot.bottom() + 3.0),
            Align2::CENTER_TOP,
            format!("{t:.xd$}s"),
            FontId::monospace(9.5),
            tick_col,
        );
    }

    let max_col = Color32::from_rgb(252, 110, 75);
    let mean_col = Color32::from_rgb(88, 196, 252);
    let max_pts: Vec<Pos2> = frames
        .iter()
        .map(|f| map(f.time_s, f.t_max_k - 273.15))
        .collect();
    let mean_pts: Vec<Pos2> = frames
        .iter()
        .map(|f| map(f.time_s, f.t_mean_k - 273.15))
        .collect();
    painter.add(egui::Shape::line(mean_pts, Stroke::new(1.8, mean_col)));
    painter.add(egui::Shape::line(max_pts, Stroke::new(2.2, max_col)));
    let probe_col = Color32::from_rgb(134, 239, 172);
    if let Some(pc) = probe_c {
        let pts: Vec<Pos2> = frames
            .iter()
            .zip(pc)
            .filter(|(_, c)| c.is_finite())
            .map(|(f, &c)| map(f.time_s, c))
            .collect();
        if pts.len() >= 2 {
            painter.add(egui::Shape::line(pts, Stroke::new(1.8, probe_col)));
        }
    }

    // Playback cursor (synced with the viewport timeline) + interpolated readouts
    if let Some(ct) = cursor_t.filter(|t| t.is_finite()) {
        let ct = ct.clamp(0.0, t_end);
        let x = map(ct, c_min).x;
        painter.line_segment(
            [Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())],
            Stroke::new(1.4, Color32::from_rgba_unmultiplied(255, 236, 160, 200)),
        );
        let hi_i = frames
            .partition_point(|f| f.time_s <= ct)
            .clamp(1, frames.len() - 1);
        let (fa, fb) = (&frames[hi_i - 1], &frames[hi_i]);
        let w = ((ct - fa.time_s) / (fb.time_s - fa.time_s).max(1e-9)).clamp(0.0, 1.0);
        let lerp = |a: f64, b: f64| a + (b - a) * w;
        let mut dots = vec![
            (lerp(fa.t_max_k, fb.t_max_k) - 273.15, max_col),
            (lerp(fa.t_mean_k, fb.t_mean_k) - 273.15, mean_col),
        ];
        if let Some(pc) = probe_c {
            dots.push((lerp(pc[hi_i - 1], pc[hi_i]), probe_col));
        }
        for (c, col) in dots {
            if c.is_finite() {
                let p = map(ct, c);
                painter.circle_filled(p, 3.6, col);
                painter.circle_stroke(p, 3.6, Stroke::new(1.0, Color32::from_rgb(14, 18, 28)));
            }
        }
    }

    painter.text(
        Pos2::new(r.left() + 8.0, r.top() + 4.0),
        Align2::LEFT_TOP,
        format!(
            "{} ({:.1}°C → {:.1}°C)",
            lang.pick("시간별 온도 변화", "Transient temperature"),
            c_min_raw,
            c_max_raw
        ),
        FontId::proportional(11.0),
        Color32::from_rgb(185, 198, 218),
    );
    // Legend
    let mut lx = r.right() - 10.0;
    let mut legend = vec![("T_mean", mean_col), ("T_max", max_col)];
    if probe_c.is_some() {
        legend.insert(0, ("Probe", probe_col));
    }
    for (lbl, col) in legend {
        let g = painter.layout_no_wrap(lbl.to_string(), FontId::proportional(10.5), col);
        lx -= g.size().x;
        painter.galley(Pos2::new(lx, r.top() + 5.0), g.clone(), col);
        lx -= 16.0;
        painter.line_segment(
            [
                Pos2::new(lx, r.top() + 11.0),
                Pos2::new(lx + 12.0, r.top() + 11.0),
            ],
            Stroke::new(2.0, col),
        );
        lx -= 10.0;
    }

    // Hover crosshair readout
    if let Some(p) = resp.hover_pos() {
        if plot.contains(p) {
            let t = ((p.x - plot.left()) / plot.width()) as f64 * t_end;
            if let Some(f) = frames.iter().min_by(|a, b| {
                (a.time_s - t)
                    .abs()
                    .partial_cmp(&(b.time_s - t).abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            }) {
                let x = map(f.time_s, c_min).x;
                painter.line_segment(
                    [Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())],
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(220, 230, 245, 110)),
                );
                resp.clone().on_hover_text(format!(
                    "t = {:.1} s\nT_max = {:.2} °C\nT_mean = {:.2} °C",
                    f.time_s,
                    f.t_max_k - 273.15,
                    f.t_mean_k - 273.15
                ));
            }
        }
    }

    // Click / drag to scrub the playback timeline
    if resp.clicked() || resp.dragged() {
        if let Some(p) = resp.interact_pointer_pos() {
            let fx = ((p.x - plot.left()) / plot.width()).clamp(0.0, 1.0) as f64;
            return Some(fx * t_end);
        }
    }
    None
}

/// Compact horizontal legend for magnitude-colored flow overlays (CFD speed, heat-flux magnitude,
/// glyph plane). Drawn bottom-left inside the 3D viewport, stacked by `slot`.
#[allow(clippy::too_many_arguments)]
pub fn draw_flow_legend(
    painter: &egui::Painter,
    viewport_rect: Rect,
    bottom_pad: f32,
    slot: usize,
    title: &str,
    range: (f32, f32),
    unit: &str,
    color_fn: fn(f32) -> [f32; 3],
) {
    let (min_val, max_val) = range;
    if !max_val.is_finite() || !min_val.is_finite() || max_val <= min_val {
        return;
    }
    let w = (viewport_rect.width() * 0.26).clamp(150.0, 230.0);
    let h = 40.0;
    let x0 = viewport_rect.left() + 12.0;
    let y0 = viewport_rect.bottom() - 12.0 - bottom_pad - (slot as f32 + 1.0) * (h + 6.0);
    let panel = Rect::from_min_size(Pos2::new(x0, y0), Vec2::new(w, h));
    painter.rect_filled(panel, 6.0, Color32::from_rgba_unmultiplied(10, 14, 22, 205));
    painter.rect_stroke(
        panel,
        6.0,
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(70, 86, 112, 160)),
        egui::StrokeKind::Inside,
    );
    painter.text(
        Pos2::new(panel.left() + 8.0, panel.top() + 4.0),
        Align2::LEFT_TOP,
        format!("{title} [{unit}]"),
        FontId::proportional(10.5),
        Color32::from_rgb(200, 212, 230),
    );
    let bar = Rect::from_min_max(
        Pos2::new(panel.left() + 8.0, panel.top() + 19.0),
        Pos2::new(panel.right() - 8.0, panel.top() + 27.0),
    );
    let mut mesh = egui::Mesh::default();
    let steps = 32;
    for i in 0..=steps {
        let f = i as f32 / steps as f32;
        let c = color_fn(f);
        let col = Color32::from_rgb(
            (c[0].clamp(0.0, 1.0) * 255.0) as u8,
            (c[1].clamp(0.0, 1.0) * 255.0) as u8,
            (c[2].clamp(0.0, 1.0) * 255.0) as u8,
        );
        let x = bar.left() + f * bar.width();
        mesh.colored_vertex(Pos2::new(x, bar.top()), col);
        mesh.colored_vertex(Pos2::new(x, bar.bottom()), col);
        if i > 0 {
            let b = (i as u32) * 2;
            mesh.add_triangle(b - 2, b - 1, b);
            mesh.add_triangle(b - 1, b + 1, b);
        }
    }
    painter.add(egui::Shape::mesh(mesh));
    let fmt = |v: f32| {
        if v.abs() >= 1.0e3 {
            crate::theme::format_compact(v)
        } else if v.abs() >= 10.0 {
            format!("{v:.0}")
        } else {
            format!("{v:.2}")
        }
    };
    let tick_col = Color32::from_rgb(150, 164, 188);
    painter.text(
        Pos2::new(bar.left(), bar.bottom() + 1.0),
        Align2::LEFT_TOP,
        if min_val == 0.0 {
            "0".to_string()
        } else {
            fmt(min_val)
        },
        FontId::monospace(9.5),
        tick_col,
    );
    painter.text(
        Pos2::new(bar.center().x, bar.bottom() + 1.0),
        Align2::CENTER_TOP,
        fmt(0.5 * (min_val + max_val)),
        FontId::monospace(9.5),
        tick_col,
    );
    painter.text(
        Pos2::new(bar.right(), bar.bottom() + 1.0),
        Align2::RIGHT_TOP,
        fmt(max_val),
        FontId::monospace(9.5),
        tick_col,
    );
}

/// Draws a vertical scientific colorbar legend on top of the 3D viewport: smooth GPU-gradient bar,
/// "nice" rounded tick values with compact k/M formatting, and the unit as a header.
pub fn draw_colorbar_overlay(
    painter: &egui::Painter,
    viewport_rect: Rect,
    colormap: ColormapKind,
    min_val: f32,
    max_val: f32,
    unit: &str,
) {
    let (lo, hi) = if min_val.is_finite() && max_val.is_finite() && max_val > min_val {
        (min_val, max_val)
    } else {
        (min_val, min_val + 1.0)
    };
    if !lo.is_finite() {
        return;
    }
    let bar_w = 14.0;
    let bar_h = (viewport_rect.height() * 0.46).clamp(110.0, 260.0);
    let right = viewport_rect.right() - 16.0;
    let top = viewport_rect.top() + 56.0;
    let bar = Rect::from_min_size(Pos2::new(right - bar_w, top), Vec2::new(bar_w, bar_h));

    let mut ticks = crate::theme::nice_ticks(lo as f64, hi as f64, 5);
    ticks.retain(|v| *v >= lo as f64 - 1e-9 && *v <= hi as f64 + 1e-9);
    let decimals = crate::theme::tick_decimals(&ticks);
    let fmt = |v: f64| -> String {
        if v.abs() >= 1.0e4 {
            crate::theme::format_compact(v as f32)
        } else {
            format!("{v:.decimals$}")
        }
    };
    let label_font = FontId::monospace(10.5);
    let max_label_w = ticks
        .iter()
        .map(|v| fmt(*v))
        .chain([
            crate::theme::format_compact(lo),
            crate::theme::format_compact(hi),
        ])
        .map(|txt| {
            painter
                .layout_no_wrap(txt, label_font.clone(), Color32::WHITE)
                .size()
                .x
        })
        .fold(24.0_f32, f32::max);
    let unit_w = painter
        .layout_no_wrap(unit.to_string(), FontId::proportional(11.0), Color32::WHITE)
        .size()
        .x;

    let panel = Rect::from_min_max(
        Pos2::new(
            right - bar_w - 12.0 - max_label_w.max(unit_w - bar_w - 4.0) - 8.0,
            top - 26.0,
        ),
        Pos2::new(right + 8.0, top + bar_h + 12.0),
    );
    painter.rect_filled(panel, 8.0, Color32::from_rgba_unmultiplied(10, 14, 22, 205));
    painter.rect_stroke(
        panel,
        8.0,
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(90, 110, 140, 90)),
        egui::StrokeKind::Inside,
    );
    painter.text(
        Pos2::new(right + 1.0, top - 9.0),
        Align2::RIGHT_BOTTOM,
        unit,
        FontId::proportional(11.0),
        Color32::from_rgb(203, 213, 225),
    );

    // Smooth gradient mesh (vertex colors interpolate between 48 rows)
    let rows = 48;
    let mut mesh = egui::Mesh::default();
    for i in 0..=rows {
        let f = i as f32 / rows as f32;
        let [r, g, b] = colormap.sample(1.0 - f);
        let col = Color32::from_rgb(
            (r * 255.0).round() as u8,
            (g * 255.0).round() as u8,
            (b * 255.0).round() as u8,
        );
        let y = bar.top() + f * bar_h;
        mesh.colored_vertex(Pos2::new(bar.left(), y), col);
        mesh.colored_vertex(Pos2::new(bar.right(), y), col);
        if i > 0 {
            let base = (2 * i) as u32;
            mesh.add_triangle(base - 2, base - 1, base);
            mesh.add_triangle(base - 1, base + 1, base);
        }
    }
    painter.add(egui::Shape::mesh(mesh));
    painter.rect_stroke(
        bar,
        2.0,
        Stroke::new(1.0, Color32::from_rgb(150, 162, 184)),
        egui::StrokeKind::Outside,
    );

    let span = (hi - lo).max(1e-9) as f64;
    let draw_tick = |v: f64, label: String, strong: bool| {
        let frac = ((hi as f64 - v) / span) as f32;
        let y = bar.top() + frac.clamp(0.0, 1.0) * bar_h;
        painter.line_segment(
            [Pos2::new(bar.left() - 4.0, y), Pos2::new(bar.left(), y)],
            Stroke::new(1.0, Color32::from_rgb(170, 182, 202)),
        );
        painter.text(
            Pos2::new(bar.left() - 7.0, y),
            Align2::RIGHT_CENTER,
            label,
            label_font.clone(),
            if strong {
                Color32::from_rgb(241, 245, 249)
            } else {
                Color32::from_rgb(203, 213, 225)
            },
        );
    };
    // Ticks that would collide with the min/max end labels are skipped
    let min_gap = 0.075 * span;
    for &v in &ticks {
        if (v - lo as f64).abs() > min_gap && (hi as f64 - v).abs() > min_gap {
            draw_tick(v, fmt(v), false);
        }
    }
    draw_tick(hi as f64, crate::theme::format_compact(hi), true);
    draw_tick(lo as f64, crate::theme::format_compact(lo), true);
}

/// Interactive Parametric Sensitivity Sweep Chart (Efficiency/COP & Net Power vs Design Parameter).
pub fn draw_parametric_sweep_chart(ui: &mut Ui, sweep: &CycleSweepResult, lang: Lang) {
    if sweep.points.len() < 2 {
        return;
    }
    let desired = Vec2::new(ui.available_width().max(260.0), 195.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 8.0, Color32::from_rgb(13, 17, 25));
    p.rect_stroke(
        rect,
        8.0,
        Stroke::new(1.0, Color32::from_rgb(44, 54, 74)),
        egui::StrokeKind::Inside,
    );

    let plot = Rect::from_min_max(
        Pos2::new(rect.left() + 52.0, rect.top() + 26.0),
        Pos2::new(rect.right() - 18.0, rect.bottom() - 32.0),
    );
    let is_cop = sweep.points.iter().any(|pt| pt.cop_cooling.is_some());

    let x_min = sweep.points.first().map(|pt| pt.x_value).unwrap_or(0.0);
    let x_max = sweep
        .points
        .last()
        .map(|pt| pt.x_value)
        .unwrap_or(1.0)
        .max(x_min + 1e-4);

    let y_vals: Vec<f64> = sweep
        .points
        .iter()
        .map(|pt| {
            if is_cop {
                pt.cop_cooling.unwrap_or(0.0)
            } else {
                pt.thermal_eff_pct
            }
        })
        .collect();
    let y2_vals: Vec<f64> = sweep
        .points
        .iter()
        .map(|pt| pt.second_law_eff_pct)
        .collect();

    let mut y_min = y_vals.iter().copied().fold(f64::INFINITY, f64::min);
    let mut y_max = y_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !is_cop {
        for &v in &y2_vals {
            y_min = y_min.min(v);
            y_max = y_max.max(v);
        }
    }
    let y_span = (y_max - y_min).max(1.0);
    y_min = (y_min - 0.1 * y_span).max(0.0);
    y_max += 0.12 * y_span;

    let map = |x: f64, y: f64| -> Pos2 {
        let fx = ((x - x_min) / (x_max - x_min)).clamp(0.0, 1.0) as f32;
        let fy = ((y - y_min) / (y_max - y_min).max(1e-6)).clamp(0.0, 1.0) as f32;
        Pos2::new(
            plot.left() + fx * plot.width(),
            plot.bottom() - fy * plot.height(),
        )
    };

    for i in 0..=4 {
        let f = i as f32 / 4.0;
        let gy = plot.bottom() - f * plot.height();
        p.line_segment(
            [Pos2::new(plot.left(), gy), Pos2::new(plot.right(), gy)],
            Stroke::new(1.0, Color32::from_rgb(28, 36, 52)),
        );
        let yv = y_min + f as f64 * (y_max - y_min);
        p.text(
            Pos2::new(plot.left() - 6.0, gy),
            Align2::RIGHT_CENTER,
            format!("{yv:.1}"),
            FontId::monospace(9.8),
            Color32::from_rgb(150, 165, 190),
        );
    }
    for i in 0..=4 {
        let f = i as f32 / 4.0;
        let gx = plot.left() + f * plot.width();
        let xv = x_min + f as f64 * (x_max - x_min);
        p.text(
            Pos2::new(gx, plot.bottom() + 12.0),
            Align2::CENTER_CENTER,
            format!("{xv:.1}"),
            FontId::monospace(9.8),
            Color32::from_rgb(150, 165, 190),
        );
    }

    let pts1: Vec<Pos2> = sweep
        .points
        .iter()
        .zip(y_vals.iter())
        .map(|(pt, &y)| map(pt.x_value, y))
        .collect();
    p.add(egui::Shape::line(
        pts1.clone(),
        Stroke::new(2.4, Color32::from_rgb(251, 146, 60)),
    ));
    for pt in &pts1 {
        p.circle_filled(*pt, 2.8, Color32::from_rgb(255, 196, 118));
    }

    if !is_cop {
        let pts2: Vec<Pos2> = sweep
            .points
            .iter()
            .zip(y2_vals.iter())
            .map(|(pt, &y)| map(pt.x_value, y))
            .collect();
        p.add(egui::Shape::line(
            pts2,
            Stroke::new(1.8, Color32::from_rgb(56, 189, 248)),
        ));
    }

    p.text(
        Pos2::new(plot.left(), rect.top() + 12.0),
        Align2::LEFT_CENTER,
        if is_cop {
            lang.pick("파라메트릭 스윕: 냉방 COP", "Parametric Sweep: Cooling COP")
        } else {
            lang.pick(
                "파라메트릭 스윕: 제1법칙 효율(주황) vs 제2법칙 효율(하늘) [%]",
                "Parametric Sweep: 1st-Law (Orange) vs 2nd-Law Eff (Blue) [%]",
            )
        },
        FontId::proportional(11.5),
        Color32::from_rgb(225, 233, 245),
    );
    p.text(
        Pos2::new(plot.center().x, rect.bottom() - 8.0),
        Align2::CENTER_CENTER,
        lang.pick(&sweep.param_label_ko, &sweep.param_label_en),
        FontId::proportional(10.8),
        Color32::from_rgb(175, 190, 215),
    );
}

/// Interactive ASHRAE Psychrometric Chart (`T_db [°C]` vs Humidity Ratio `W [g/kg_da]`)
/// showing constant-RH curves (20%..100%), ASHRAE 55 thermal comfort zone, and HVAC coil process vector.
pub fn draw_psychrometric_chart(ui: &mut Ui, coil: &HvacCoilResult, lang: Lang) {
    let desired = Vec2::new(ui.available_width().max(320.0), 275.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 8.0, Color32::from_rgb(12, 16, 24));
    p.rect_stroke(
        rect,
        8.0,
        Stroke::new(1.0, Color32::from_rgb(44, 54, 74)),
        egui::StrokeKind::Inside,
    );

    let plot = Rect::from_min_max(
        Pos2::new(rect.left() + 48.0, rect.top() + 26.0),
        Pos2::new(rect.right() - 22.0, rect.bottom() - 34.0),
    );

    let t_min = 0.0_f64;
    let t_max = 46.0_f64;
    let w_min = 0.0_f64;
    let w_max = 32.0_f64; // g/kg_da
    let map = |tc: f64, wg: f64| -> Pos2 {
        let fx = ((tc - t_min) / (t_max - t_min)).clamp(0.0, 1.0) as f32;
        let fy = ((wg - w_min) / (w_max - w_min)).clamp(0.0, 1.0) as f32;
        Pos2::new(
            plot.left() + fx * plot.width(),
            plot.bottom() - fy * plot.height(),
        )
    };

    // Grid
    for t_tick in (0..=45).step_by(5) {
        let x = map(t_tick as f64, 0.0).x;
        p.line_segment(
            [Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())],
            Stroke::new(1.0, Color32::from_rgb(24, 31, 44)),
        );
        p.text(
            Pos2::new(x, plot.bottom() + 12.0),
            Align2::CENTER_CENTER,
            format!("{t_tick}°C"),
            FontId::monospace(9.5),
            Color32::from_rgb(145, 160, 185),
        );
    }
    for w_tick in (0..=30).step_by(5) {
        let y = map(0.0, w_tick as f64).y;
        p.line_segment(
            [Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)],
            Stroke::new(1.0, Color32::from_rgb(24, 31, 44)),
        );
        p.text(
            Pos2::new(plot.left() - 6.0, y),
            Align2::RIGHT_CENTER,
            format!("{w_tick}"),
            FontId::monospace(9.5),
            Color32::from_rgb(145, 160, 185),
        );
    }

    // ASHRAE 55 Thermal Comfort Zone polygon (20..26.5°C, 30%..65% RH, W <= 12.5 g/kg)
    let c_bl = map(20.0, 4.4);
    let c_br = map(26.5, 6.5);
    let c_tr = map(26.5, 12.5);
    let c_tl = map(20.0, 9.5);
    p.add(egui::Shape::convex_polygon(
        vec![c_bl, c_br, c_tr, c_tl],
        Color32::from_rgba_unmultiplied(52, 211, 153, 38),
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(52, 211, 153, 130)),
    ));

    // Constant RH curves (20%, 40%, 60%, 80%, 100%)
    for &rh in &[0.20, 0.40, 0.60, 0.80, 1.00] {
        let curve = psychro_rh_curve(t_min, t_max, rh, coil.inlet.p_total_pa, 46);
        let pts: Vec<Pos2> = curve
            .into_iter()
            .filter(|&(_, wg)| wg <= w_max + 0.5)
            .map(|(tc, wg)| map(tc, wg.min(w_max)))
            .collect();
        if pts.len() >= 2 {
            let is_sat = (rh - 1.0).abs() < 1e-3;
            let col = if is_sat {
                Color32::from_rgb(96, 185, 255)
            } else {
                Color32::from_rgb(65, 92, 132)
            };
            p.add(egui::Shape::line(
                pts.clone(),
                Stroke::new(if is_sat { 2.2 } else { 1.1 }, col),
            ));
            if let Some(&last) = pts.last() {
                p.text(
                    Pos2::new(
                        (last.x - 10.0).max(plot.left() + 18.0),
                        (last.y - 6.0).max(plot.top() + 8.0),
                    ),
                    Align2::CENTER_CENTER,
                    format!("{:.0}%", rh * 100.0),
                    FontId::monospace(8.8),
                    col,
                );
            }
        }
    }

    // HVAC Cooling/Heating Process Line: Inlet -> Outlet (-> dashed to Coil ADP)
    let p_in = map(coil.inlet.t_db_c(), coil.inlet.w_g_per_kg());
    let p_out = map(coil.outlet.t_db_c(), coil.outlet.w_g_per_kg());
    let p_adp = map(coil.coil_adp.t_db_c(), coil.coil_adp.w_g_per_kg());

    p.line_segment(
        [p_out, p_adp],
        Stroke::new(1.2, Color32::from_rgb(100, 116, 139)),
    );
    p.line_segment(
        [p_in, p_out],
        Stroke::new(3.0, Color32::from_rgb(251, 146, 60)),
    );

    p.circle_filled(p_adp, 4.0, Color32::from_rgb(56, 189, 248));
    p.circle_filled(p_in, 5.5, Color32::from_rgb(248, 113, 113));
    p.circle_filled(p_out, 5.5, Color32::from_rgb(52, 211, 153));

    p.text(
        Pos2::new(p_in.x + 8.0, p_in.y - 8.0),
        Align2::LEFT_CENTER,
        lang.pick("입구 공기", "Inlet"),
        FontId::proportional(10.5),
        Color32::from_rgb(248, 113, 113),
    );
    p.text(
        Pos2::new(p_out.x + 8.0, p_out.y + 10.0),
        Align2::LEFT_CENTER,
        lang.pick("급기 출구", "Supply"),
        FontId::proportional(10.5),
        Color32::from_rgb(52, 211, 153),
    );

    p.text(
        Pos2::new(plot.left(), rect.top() + 12.0),
        Align2::LEFT_CENTER,
        lang.pick(
            "습공기선도 (Psychrometric Chart · ASHRAE 55 쾌적영역 녹색)",
            "ASHRAE Psychrometric Chart (Green = ASHRAE 55 Comfort Zone)",
        ),
        FontId::proportional(11.8),
        Color32::from_rgb(225, 235, 248),
    );
    p.text(
        Pos2::new(plot.center().x, rect.bottom() - 8.0),
        Align2::CENTER_CENTER,
        lang.pick("건구 온도 T_db [°C]", "Dry-Bulb Temperature T_db [°C]"),
        FontId::proportional(10.8),
        Color32::from_rgb(175, 190, 215),
    );
    p.text(
        Pos2::new(rect.left() + 8.0, plot.top() - 2.0),
        Align2::LEFT_CENTER,
        "W [g/kg]",
        FontId::monospace(9.5),
        Color32::from_rgb(175, 190, 215),
    );
}

/// Renders a 1D spatial temperature profile `T(coord_mm)` along X, Y, or Z centerline.
pub fn draw_line_profile_chart(
    ui: &mut Ui,
    pts: &[LineProfilePoint],
    axis_label: &str,
    lang: Lang,
) {
    if pts.len() < 2 {
        return;
    }
    let desired = Vec2::new(ui.available_width().max(200.0), 145.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 6.0, Color32::from_rgb(14, 18, 28));
    p.rect_stroke(
        rect,
        6.0,
        Stroke::new(1.0, Color32::from_rgb(42, 52, 72)),
        egui::StrokeKind::Inside,
    );
    let plot = Rect::from_min_max(
        Pos2::new(rect.left() + 42.0, rect.top() + 20.0),
        Pos2::new(rect.right() - 12.0, rect.bottom() - 24.0),
    );
    let x_min = pts.first().map(|q| q.coord_mm).unwrap_or(0.0);
    let x_max = pts
        .last()
        .map(|q| q.coord_mm)
        .unwrap_or(1.0)
        .max(x_min + 0.1);
    let mut y_min = pts.iter().map(|q| q.t_c).fold(f64::INFINITY, f64::min);
    let mut y_max = pts.iter().map(|q| q.t_c).fold(f64::NEG_INFINITY, f64::max);
    let y_span = (y_max - y_min).max(1.0);
    y_min -= 0.08 * y_span;
    y_max += 0.10 * y_span;

    let map = |x: f64, y: f64| -> Pos2 {
        let fx = ((x - x_min) / (x_max - x_min)).clamp(0.0, 1.0) as f32;
        let fy = ((y - y_min) / (y_max - y_min).max(1e-6)).clamp(0.0, 1.0) as f32;
        Pos2::new(
            plot.left() + fx * plot.width(),
            plot.bottom() - fy * plot.height(),
        )
    };
    for i in 0..=3 {
        let f = i as f32 / 3.0;
        let gy = plot.bottom() - f * plot.height();
        p.line_segment(
            [Pos2::new(plot.left(), gy), Pos2::new(plot.right(), gy)],
            Stroke::new(1.0, Color32::from_rgb(26, 33, 48)),
        );
        let yv = y_min + f as f64 * (y_max - y_min);
        p.text(
            Pos2::new(plot.left() - 4.0, gy),
            Align2::RIGHT_CENTER,
            format!("{yv:.0}°"),
            FontId::monospace(9.2),
            Color32::from_rgb(148, 163, 184),
        );
    }
    let line: Vec<Pos2> = pts.iter().map(|q| map(q.coord_mm, q.t_c)).collect();
    p.add(egui::Shape::line(
        line,
        Stroke::new(2.2, Color32::from_rgb(56, 189, 248)),
    ));
    p.text(
        Pos2::new(plot.left(), rect.top() + 9.0),
        Align2::LEFT_CENTER,
        format!(
            "{} ({axis_label}: {:.1}→{:.1} mm)",
            lang.pick("1D 중심선 온도 분포", "1D Centerline Profile"),
            x_min,
            x_max
        ),
        FontId::proportional(10.5),
        Color32::from_rgb(205, 218, 238),
    );
    p.text(
        Pos2::new(plot.center().x, rect.bottom() - 8.0),
        Align2::CENTER_CENTER,
        format!("{axis_label} [mm]"),
        FontId::monospace(9.5),
        Color32::from_rgb(148, 163, 184),
    );
}

/// Renders the JEDEC JESD51-12 Thermal Derating Curve `P_max(T_A)` with the current operating point marker.
pub fn draw_jedec_derating_chart(ui: &mut Ui, jm: &JedecThermalMetrics, lang: Lang) {
    if jm.derating_curve.len() < 2 {
        return;
    }
    let desired = Vec2::new(ui.available_width().max(200.0), 135.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 6.0, Color32::from_rgb(14, 18, 28));
    p.rect_stroke(
        rect,
        6.0,
        Stroke::new(1.0, Color32::from_rgb(42, 52, 72)),
        egui::StrokeKind::Inside,
    );
    let plot = Rect::from_min_max(
        Pos2::new(rect.left() + 42.0, rect.top() + 20.0),
        Pos2::new(rect.right() - 12.0, rect.bottom() - 22.0),
    );

    let x_min = jm.derating_curve.first().unwrap().t_ambient_c;
    let x_max = jm
        .derating_curve
        .last()
        .unwrap()
        .t_ambient_c
        .max(x_min + 10.0);
    let y_max = jm
        .derating_curve
        .iter()
        .map(|q| q.p_max_w)
        .fold(jm.power_w, f64::max)
        .max(1.0)
        * 1.12;
    let map = |x: f64, y: f64| -> Pos2 {
        let fx = ((x - x_min) / (x_max - x_min)).clamp(0.0, 1.0) as f32;
        let fy = (y / y_max).clamp(0.0, 1.0) as f32;
        Pos2::new(
            plot.left() + fx * plot.width(),
            plot.bottom() - fy * plot.height(),
        )
    };

    for i in 0..=3 {
        let f = i as f32 / 3.0;
        let gy = plot.bottom() - f * plot.height();
        p.line_segment(
            [Pos2::new(plot.left(), gy), Pos2::new(plot.right(), gy)],
            Stroke::new(1.0, Color32::from_rgb(26, 33, 48)),
        );
        p.text(
            Pos2::new(plot.left() - 4.0, gy),
            Align2::RIGHT_CENTER,
            format!("{:.0}W", f as f64 * y_max),
            FontId::monospace(8.8),
            Color32::from_rgb(148, 163, 184),
        );
    }

    let line: Vec<Pos2> = jm
        .derating_curve
        .iter()
        .map(|q| map(q.t_ambient_c, q.p_max_w))
        .collect();
    p.add(egui::Shape::line(
        line,
        Stroke::new(2.2, Color32::from_rgb(56, 189, 248)),
    ));

    // Current operating point (T_A, P)
    let op = map(jm.t_ambient_c, jm.power_w);
    let op_col = if jm.power_w <= jm.p_max_at_ambient_w {
        Color32::from_rgb(74, 222, 128)
    } else {
        Color32::from_rgb(248, 113, 113)
    };
    p.circle_filled(op, 4.5, op_col);
    p.text(
        Pos2::new(
            (op.x + 6.0).min(plot.right() - 56.0),
            (op.y - 8.0).max(plot.top() + 8.0),
        ),
        Align2::LEFT_CENTER,
        format!("{:.0}W@{:.0}°C", jm.power_w, jm.t_ambient_c),
        FontId::monospace(9.0),
        op_col,
    );

    p.text(
        Pos2::new(plot.left(), rect.top() + 9.0),
        Align2::LEFT_CENTER,
        lang.pick(
            "JEDEC JESD51-12 전력 디레이팅 P_max(T_A)",
            "JEDEC JESD51-12 Power Derating P_max(T_A)",
        ),
        FontId::proportional(10.2),
        Color32::from_rgb(205, 218, 238),
    );
    p.text(
        Pos2::new(plot.center().x, rect.bottom() - 8.0),
        Align2::CENTER_CENTER,
        format!("T_A: {:.0}°C → T_J,max {:.0}°C", x_min, x_max),
        FontId::monospace(9.0),
        Color32::from_rgb(148, 163, 184),
    );
}

/// Renders a compact horizontal trade-off bar chart comparing Peak `T_max` across DOE scenarios.
pub fn draw_doe_comparison_chart(ui: &mut Ui, doe: &DoeMatrixResult, lang: Lang) {
    if doe.rows.is_empty() {
        return;
    }
    let row_h = 20.0;
    let h = 24.0 + doe.rows.len() as f32 * row_h + 8.0;
    let desired = Vec2::new(ui.available_width().max(210.0), h);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 6.0, Color32::from_rgb(14, 18, 28));
    p.rect_stroke(
        rect,
        6.0,
        Stroke::new(1.0, Color32::from_rgb(42, 52, 72)),
        egui::StrokeKind::Inside,
    );
    p.text(
        Pos2::new(rect.left() + 8.0, rect.top() + 10.0),
        Align2::LEFT_CENTER,
        lang.pick(
            "DOE 시나리오별 최고온도 비교 (★=파레토 최적)",
            "DOE Peak Temperature Comparison (★=Pareto)",
        ),
        FontId::proportional(10.2),
        Color32::from_rgb(205, 218, 238),
    );

    let t_cap = doe.rows.iter().map(|r| r.t_max_c).fold(40.0_f64, f64::max) * 1.12;
    let label_w = 108.0_f32;
    let bar_x0 = rect.left() + label_w;
    let max_bar_w = (rect.right() - bar_x0 - 54.0).max(40.0);

    for (i, r) in doe.rows.iter().enumerate() {
        let y0 = rect.top() + 22.0 + i as f32 * row_h;
        let short_name: String = r.name.chars().take(15).collect();
        p.text(
            Pos2::new(rect.left() + 6.0, y0 + 8.0),
            Align2::LEFT_CENTER,
            short_name,
            FontId::monospace(8.8),
            Color32::from_rgb(190, 204, 224),
        );
        let frac = (r.t_max_c / t_cap.max(1.0)).clamp(0.05, 1.0) as f32;
        let fill = match r.verdict {
            AuditVerdict::Pass => Color32::from_rgb(34, 197, 94),
            AuditVerdict::Marginal => Color32::from_rgb(245, 158, 11),
            AuditVerdict::Fail => Color32::from_rgb(239, 68, 68),
        };
        let bar_rect = Rect::from_min_size(
            Pos2::new(bar_x0, y0 + 2.0),
            Vec2::new(frac * max_bar_w, 13.0),
        );
        p.rect_filled(bar_rect, 3.0, fill);
        p.text(
            Pos2::new(bar_rect.right() + 4.0, y0 + 8.5),
            Align2::LEFT_CENTER,
            format!(
                "{:.1}°C{}",
                r.t_max_c,
                if r.is_pareto_optimal { " ★" } else { "" }
            ),
            FontId::monospace(8.8),
            Color32::from_rgb(230, 240, 252),
        );
    }
}
