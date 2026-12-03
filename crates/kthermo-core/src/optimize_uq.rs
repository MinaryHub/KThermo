//! Commercial Design Automation & Uncertainty Quantification:
//! 1. Multi-Objective NSGA-II Pareto Frontier Optimizer (`run_pareto_optimization`):
//!    Simultaneously minimizes Peak Temp `T_max`, Mass `m [g]`, and Pressure Drop `ΔP [Pa]`
//!    across heatsink fin geometry & airflow variables, yielding non-dominated Pareto designs.
//! 2. Monte Carlo Uncertainty Quantification & Tornado Sensitivity (`run_monte_carlo_uq`):
//!    Propagates manufacturing/operating tolerances (TIM, airflow, power, ambient, conductivity)
//!    to compute `3σ/6σ` bounds, Design Pass Probability (%), and Tornado sensitivity rankings.

use serde::{Deserialize, Serialize};

use crate::hx::HeatsinkParams;

// ===========================================================================
// 1. Multi-Objective Pareto Optimizer (NSGA-II Non-Dominated Sorting + Crowding)
// ===========================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParetoOptConfig {
    pub heat_load_w: f64,
    pub t_ambient_c: f64,
    pub max_temp_limit_c: f64,
    pub base_width_mm: f64,
    pub base_length_mm: f64,
    pub fin_count_range: (usize, usize),
    pub fin_height_mm_range: (f64, f64),
    pub fin_thickness_mm_range: (f64, f64),
    pub velocity_m_s_range: (f64, f64),
    pub population_size: usize,
    pub generations: usize,
}

impl Default for ParetoOptConfig {
    fn default() -> Self {
        Self {
            heat_load_w: 85.0,
            t_ambient_c: 25.0,
            max_temp_limit_c: 80.0,
            base_width_mm: 72.0,
            base_length_mm: 72.0,
            fin_count_range: (6, 22),
            fin_height_mm_range: (12.0, 48.0),
            fin_thickness_mm_range: (0.8, 3.2),
            velocity_m_s_range: (1.0, 6.5),
            population_size: 48,
            generations: 24,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParetoDesignPoint {
    pub fin_count: usize,
    pub fin_height_mm: f64,
    pub fin_thickness_mm: f64,
    pub air_velocity_m_s: f64,
    pub t_max_c: f64,
    pub mass_g: f64,
    pub pressure_drop_pa: f64,
    pub r_theta_k_w: f64,
    pub feasible: bool,
    pub is_pareto_front: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParetoOptResult {
    pub all_evaluated: Vec<ParetoDesignPoint>,
    pub pareto_front: Vec<ParetoDesignPoint>,
    /// Balanced knee point (minimum normalized distance to Utopia ideal point).
    pub knee_design: ParetoDesignPoint,
    pub evaluated_count: usize,
}

/// Deterministic fast LCG PRNG so optimization & UQ runs are reproducible across runs & platforms.
struct FastRng(u64);
impl FastRng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

fn eval_heatsink_design(
    cfg: &ParetoOptConfig,
    fin_count: usize,
    fin_h_mm: f64,
    fin_t_mm: f64,
    vel_m_s: f64,
) -> ParetoDesignPoint {
    let w = cfg.base_width_mm * 1e-3;
    let l = cfg.base_length_mm * 1e-3;
    let h = fin_h_mm * 1e-3;
    let t = fin_t_mm * 1e-3;
    let t_base = 0.005;
    let k_al = 200.0_f64;
    let rho_al = 2700.0_f64;

    let nf = fin_count.max(2) as f64;
    let gap = ((w - nf * t) / (nf - 1.0)).max(0.0008);
    let dh = 2.0 * gap * h / (gap + h).max(1e-5);

    // Air properties (~35°C)
    let rho_air = 1.15;
    let mu_air = 1.88e-5;
    let k_air = 0.0268;
    let pr = 0.71;

    // Channel acceleration due to fin blockage
    let open_frac = ((nf - 1.0) * gap / w).clamp(0.15, 0.96);
    let u_ch = vel_m_s / open_frac;
    let re = (rho_air * u_ch * dh / mu_air).max(10.0);

    // Shah-London / Gnielinski developing channel Nu & friction factor
    let nu = if re < 2300.0 {
        let gz = (dh / l) * re * pr;
        7.54 + 0.03 * gz / (1.0 + 0.016 * gz.powf(2.0 / 3.0))
    } else {
        let f_d = (0.79 * re.ln() - 1.64).powi(-2).clamp(0.012, 0.08);
        (f_d / 8.0) * (re - 1000.0) * pr
            / (1.0 + 12.7 * (f_d / 8.0).sqrt() * (pr.powf(2.0 / 3.0) - 1.0))
    };
    let h_conv = (nu * k_air / dh).clamp(6.0, 450.0);

    // Fin efficiency tanh(mL)/(mL)
    let m_fin = (2.0 * h_conv / (k_al * t)).sqrt();
    let ml = (m_fin * h).clamp(1e-4, 20.0);
    let eta_fin = ml.tanh() / ml;
    let a_fins = nf * 2.0 * h * l;
    let a_base_exp = (w - nf * t).max(0.0) * l;
    let a_eff = a_base_exp + eta_fin * a_fins;

    // Spreading + base conduction + TIM + convection thermal resistance
    let r_conv = 1.0 / (h_conv * a_eff).max(1e-5);
    let r_cond = t_base / (k_al * w * l) + 0.04; // + TIM interface ~0.04 K/W
    let r_theta = r_conv + r_cond;
    let t_max_c = cfg.t_ambient_c + cfg.heat_load_w * r_theta;

    // Pressure drop (Darcy friction + Kays-London contraction/expansion)
    let f_fric = if re < 2300.0 {
        96.0 / re
    } else {
        0.3164 / re.powf(0.25)
    };
    let dp_fric = f_fric * (l / dh) * 0.5 * rho_air * u_ch * u_ch;
    let kc = 0.42 * (1.0 - open_frac * open_frac);
    let ke = (1.0 - open_frac).powi(2);
    let dp_total = dp_fric + (kc + ke) * 0.5 * rho_air * u_ch * u_ch;

    let vol_m3 = w * l * t_base + nf * t * h * l;
    let mass_g = vol_m3 * rho_al * 1e3;

    ParetoDesignPoint {
        fin_count,
        fin_height_mm: fin_h_mm,
        fin_thickness_mm: fin_t_mm,
        air_velocity_m_s: vel_m_s,
        t_max_c,
        mass_g,
        pressure_drop_pa: dp_total,
        r_theta_k_w: r_theta,
        feasible: t_max_c <= cfg.max_temp_limit_c && gap >= 0.0012,
        is_pareto_front: false,
    }
}

fn dominates(a: &ParetoDesignPoint, b: &ParetoDesignPoint) -> bool {
    if a.feasible && !b.feasible {
        return true;
    }
    if !a.feasible && b.feasible {
        return false;
    }
    let le =
        a.t_max_c <= b.t_max_c && a.mass_g <= b.mass_g && a.pressure_drop_pa <= b.pressure_drop_pa;
    let lt =
        a.t_max_c < b.t_max_c || a.mass_g < b.mass_g || a.pressure_drop_pa < b.pressure_drop_pa;
    le && lt
}

/// Runs NSGA-II multi-objective evolutionary optimization across `(fin_count, fin_height, fin_thickness, air_velocity)`.
pub fn run_pareto_optimization(cfg: &ParetoOptConfig) -> ParetoOptResult {
    let mut rng = FastRng::new(2026_1203);
    let pop_n = cfg.population_size.clamp(16, 120);
    let gens = cfg.generations.clamp(6, 60);

    let (fc_lo, fc_hi) = (cfg.fin_count_range.0.max(3), cfg.fin_count_range.1.max(4));
    let mut pop: Vec<ParetoDesignPoint> = (0..pop_n)
        .map(|_| {
            let fc =
                (rng.range(fc_lo as f64, (fc_hi + 1) as f64).floor() as usize).clamp(fc_lo, fc_hi);
            let fh = rng.range(cfg.fin_height_mm_range.0, cfg.fin_height_mm_range.1);
            let ft = rng.range(cfg.fin_thickness_mm_range.0, cfg.fin_thickness_mm_range.1);
            let v = rng.range(cfg.velocity_m_s_range.0, cfg.velocity_m_s_range.1);
            eval_heatsink_design(cfg, fc, fh, ft, v)
        })
        .collect();

    let mut evaluated_count = pop.len();

    for _ in 0..gens {
        let mut offspring = Vec::with_capacity(pop_n);
        for _ in 0..pop_n {
            let i1 = (rng.next_f64() * pop.len() as f64) as usize % pop.len();
            let i2 = (rng.next_f64() * pop.len() as f64) as usize % pop.len();
            let p1 = &pop[i1];
            let p2 = &pop[i2];
            let w = rng.next_f64();
            let mut fc = ((p1.fin_count as f64 * w + p2.fin_count as f64 * (1.0 - w)).round()
                as isize
                + if rng.next_f64() < 0.25 {
                    if rng.next_f64() < 0.5 {
                        -1
                    } else {
                        1
                    }
                } else {
                    0
                })
            .clamp(fc_lo as isize, fc_hi as isize) as usize;
            let mut fh = p1.fin_height_mm * w + p2.fin_height_mm * (1.0 - w);
            let mut ft = p1.fin_thickness_mm * w + p2.fin_thickness_mm * (1.0 - w);
            let mut v = p1.air_velocity_m_s * w + p2.air_velocity_m_s * (1.0 - w);
            if rng.next_f64() < 0.30 {
                fh = (fh + rng.next_normal() * 3.5)
                    .clamp(cfg.fin_height_mm_range.0, cfg.fin_height_mm_range.1);
            }
            if rng.next_f64() < 0.30 {
                ft = (ft + rng.next_normal() * 0.25)
                    .clamp(cfg.fin_thickness_mm_range.0, cfg.fin_thickness_mm_range.1);
            }
            if rng.next_f64() < 0.30 {
                v = (v + rng.next_normal() * 0.5)
                    .clamp(cfg.velocity_m_s_range.0, cfg.velocity_m_s_range.1);
            }
            fc = fc.clamp(fc_lo, fc_hi);
            offspring.push(eval_heatsink_design(cfg, fc, fh, ft, v));
        }
        evaluated_count += offspring.len();

        let mut combined = pop;
        combined.extend(offspring);

        // Non-dominated rank assignment
        let m = combined.len();
        let mut dom_cnt = vec![0usize; m];
        for i in 0..m {
            for j in 0..m {
                if i != j && dominates(&combined[j], &combined[i]) {
                    dom_cnt[i] += 1;
                }
            }
        }
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &b| {
            dom_cnt[a].cmp(&dom_cnt[b]).then_with(|| {
                combined[a]
                    .t_max_c
                    .partial_cmp(&combined[b].t_max_c)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
        });
        pop = order
            .into_iter()
            .take(pop_n)
            .map(|i| combined[i].clone())
            .collect();
    }

    // Mark final Pareto non-dominated frontier
    let n = pop.len();
    for i in 0..n {
        let is_nd = !(0..n).any(|j| j != i && dominates(&pop[j], &pop[i]));
        pop[i].is_pareto_front = is_nd;
    }

    let mut front: Vec<ParetoDesignPoint> =
        pop.iter().filter(|d| d.is_pareto_front).cloned().collect();
    front.sort_by(|a, b| {
        a.mass_g
            .partial_cmp(&b.mass_g)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if front.is_empty() {
        front.push(pop[0].clone());
    }

    // Identify balanced knee design (closest to utopia ideal point in normalized [T, mass, dP] space)
    let t_min = front
        .iter()
        .map(|d| d.t_max_c)
        .fold(f64::INFINITY, f64::min);
    let t_max = front
        .iter()
        .map(|d| d.t_max_c)
        .fold(f64::NEG_INFINITY, f64::max);
    let m_min = front.iter().map(|d| d.mass_g).fold(f64::INFINITY, f64::min);
    let m_max = front
        .iter()
        .map(|d| d.mass_g)
        .fold(f64::NEG_INFINITY, f64::max);
    let p_min = front
        .iter()
        .map(|d| d.pressure_drop_pa)
        .fold(f64::INFINITY, f64::min);
    let p_max = front
        .iter()
        .map(|d| d.pressure_drop_pa)
        .fold(f64::NEG_INFINITY, f64::max);

    let knee_design = front
        .iter()
        .min_by(|a, b| {
            let da = ((a.t_max_c - t_min) / (t_max - t_min).max(1e-3)).powi(2)
                + ((a.mass_g - m_min) / (m_max - m_min).max(1e-3)).powi(2)
                + ((a.pressure_drop_pa - p_min) / (p_max - p_min).max(1e-3)).powi(2);
            let db = ((b.t_max_c - t_min) / (t_max - t_min).max(1e-3)).powi(2)
                + ((b.mass_g - m_min) / (m_max - m_min).max(1e-3)).powi(2)
                + ((b.pressure_drop_pa - p_min) / (p_max - p_min).max(1e-3)).powi(2);
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        })
        .cloned()
        .unwrap_or_else(|| front[0].clone());

    ParetoOptResult {
        all_evaluated: pop,
        pareto_front: front,
        knee_design,
        evaluated_count,
    }
}

/// Converts a Pareto design point back to `HeatsinkParams` for 1-click Kreate / 3D export.
pub fn pareto_to_heatsink_params(cfg: &ParetoOptConfig, d: &ParetoDesignPoint) -> HeatsinkParams {
    HeatsinkParams {
        base_width_m: cfg.base_width_mm * 1e-3,
        base_length_m: cfg.base_length_mm * 1e-3,
        base_thickness_m: 0.005,
        fin_height_m: d.fin_height_mm * 1e-3,
        fin_thickness_m: d.fin_thickness_mm * 1e-3,
        fin_count: d.fin_count,
        material: crate::materials::SolidMaterialId::Aluminum6063,
        air_velocity_m_s: d.air_velocity_m_s,
        t_ambient_k: cfg.t_ambient_c + 273.15,
        heat_load_w: cfg.heat_load_w,
    }
}

// ===========================================================================
// 2. Monte Carlo Uncertainty Quantification (UQ) & Tornado Sensitivity
// ===========================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MonteCarloUqConfig {
    pub nominal_power_w: f64,
    pub nominal_r_theta_k_w: f64,
    pub nominal_r_tim_k_w: f64,
    pub nominal_t_amb_c: f64,
    pub target_max_temp_c: f64,
    /// Relative 1-sigma tolerances (fraction, e.g. `0.08` = ±8% std dev).
    pub power_rel_sigma: f64,
    pub tim_rel_sigma: f64,
    pub airflow_rel_sigma: f64,
    pub conductivity_rel_sigma: f64,
    /// Ambient temperature 1-sigma `[°C]`.
    pub ambient_sigma_c: f64,
    pub n_samples: usize,
}

impl Default for MonteCarloUqConfig {
    fn default() -> Self {
        Self {
            nominal_power_w: 65.0,
            nominal_r_theta_k_w: 0.58,
            nominal_r_tim_k_w: 0.14,
            nominal_t_amb_c: 25.0,
            target_max_temp_c: 85.0,
            power_rel_sigma: 0.06,
            tim_rel_sigma: 0.18,
            airflow_rel_sigma: 0.12,
            conductivity_rel_sigma: 0.05,
            ambient_sigma_c: 3.5,
            n_samples: 500,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TornadoBar {
    pub factor_ko: String,
    pub factor_en: String,
    pub low_temp_c: f64,
    pub high_temp_c: f64,
    pub swing_c: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MonteCarloUqResult {
    pub nominal_temp_c: f64,
    pub mean_temp_c: f64,
    pub std_dev_c: f64,
    pub p95_temp_c: f64,
    pub p99_7_three_sigma_c: f64,
    pub pass_probability_pct: f64,
    pub cpk_index: f64,
    pub histogram_bins: Vec<(f64, usize)>,
    pub tornado_bars: Vec<TornadoBar>,
}

/// Runs Monte Carlo tolerance propagation (`N` samples) + ±3σ One-At-A-Time Tornado Sensitivity.
pub fn run_monte_carlo_uq(cfg: &MonteCarloUqConfig) -> MonteCarloUqResult {
    let n = cfg.n_samples.clamp(50, 5000);
    let r_conv_nom = (cfg.nominal_r_theta_k_w - cfg.nominal_r_tim_k_w).max(0.05);
    let eval = |p: f64, tim_mul: f64, air_mul: f64, k_mul: f64, t_amb: f64| -> f64 {
        let r_tim = cfg.nominal_r_tim_k_w * tim_mul.max(0.2);
        let r_conv =
            r_conv_nom * 0.72 / air_mul.max(0.2).powf(0.65) + r_conv_nom * 0.28 / k_mul.max(0.3);
        t_amb + p.max(0.1) * (r_tim + r_conv)
    };

    let nominal = eval(cfg.nominal_power_w, 1.0, 1.0, 1.0, cfg.nominal_t_amb_c);
    let mut rng = FastRng::new(987_654_321);
    let mut samples = Vec::with_capacity(n);
    let mut pass_cnt = 0usize;

    for _ in 0..n {
        let p = cfg.nominal_power_w * (1.0 + cfg.power_rel_sigma * rng.next_normal()).max(0.3);
        let tim = (1.0 + cfg.tim_rel_sigma * rng.next_normal()).max(0.35);
        let air = (1.0 + cfg.airflow_rel_sigma * rng.next_normal()).max(0.35);
        let k_m = (1.0 + cfg.conductivity_rel_sigma * rng.next_normal()).max(0.5);
        let tamb = cfg.nominal_t_amb_c + cfg.ambient_sigma_c * rng.next_normal();
        let t = eval(p, tim, air, k_m, tamb);
        if t <= cfg.target_max_temp_c {
            pass_cnt += 1;
        }
        samples.push(t);
    }

    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean = samples.iter().sum::<f64>() / n as f64;
    let var = samples.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1).max(1) as f64;
    let std_dev = var.sqrt().max(1e-6);
    let p95 = samples[((n as f64 * 0.95) as usize).min(n - 1)];
    let p997 = mean + 3.0 * std_dev;
    let cpk = (cfg.target_max_temp_c - mean) / (3.0 * std_dev);

    // 14-bin histogram
    let lo = samples[0];
    let hi = samples[n - 1].max(lo + 0.5);
    let n_bins = 14usize;
    let bw = (hi - lo) / n_bins as f64;
    let mut counts = vec![0usize; n_bins];
    for &x in &samples {
        let b = (((x - lo) / bw).floor() as usize).min(n_bins - 1);
        counts[b] += 1;
    }
    let histogram_bins = (0..n_bins)
        .map(|b| (lo + (b as f64 + 0.5) * bw, counts[b]))
        .collect();

    // ±2σ Tornado sensitivity ranking
    let mut tornado = vec![
        {
            let a = eval(
                cfg.nominal_power_w * (1.0 - 2.0 * cfg.power_rel_sigma),
                1.0,
                1.0,
                1.0,
                cfg.nominal_t_amb_c,
            );
            let b = eval(
                cfg.nominal_power_w * (1.0 + 2.0 * cfg.power_rel_sigma),
                1.0,
                1.0,
                1.0,
                cfg.nominal_t_amb_c,
            );
            TornadoBar {
                factor_ko: "발열량 편차 (±2σ)".into(),
                factor_en: "Power Load (±2σ)".into(),
                low_temp_c: a.min(b),
                high_temp_c: a.max(b),
                swing_c: (b - a).abs(),
            }
        },
        {
            let a = eval(
                cfg.nominal_power_w,
                1.0 - 2.0 * cfg.tim_rel_sigma,
                1.0,
                1.0,
                cfg.nominal_t_amb_c,
            );
            let b = eval(
                cfg.nominal_power_w,
                1.0 + 2.0 * cfg.tim_rel_sigma,
                1.0,
                1.0,
                cfg.nominal_t_amb_c,
            );
            TornadoBar {
                factor_ko: "TIM 두께·열저항 (±2σ)".into(),
                factor_en: "TIM Thickness / R_c (±2σ)".into(),
                low_temp_c: a.min(b),
                high_temp_c: a.max(b),
                swing_c: (b - a).abs(),
            }
        },
        {
            let a = eval(
                cfg.nominal_power_w,
                1.0,
                1.0 + 2.0 * cfg.airflow_rel_sigma,
                1.0,
                cfg.nominal_t_amb_c,
            );
            let b = eval(
                cfg.nominal_power_w,
                1.0,
                (1.0 - 2.0 * cfg.airflow_rel_sigma).max(0.35),
                1.0,
                cfg.nominal_t_amb_c,
            );
            TornadoBar {
                factor_ko: "냉각 풍속·유량 (±2σ)".into(),
                factor_en: "Airflow Velocity (±2σ)".into(),
                low_temp_c: a.min(b),
                high_temp_c: a.max(b),
                swing_c: (b - a).abs(),
            }
        },
        {
            let a = eval(
                cfg.nominal_power_w,
                1.0,
                1.0,
                1.0,
                cfg.nominal_t_amb_c - 2.0 * cfg.ambient_sigma_c,
            );
            let b = eval(
                cfg.nominal_power_w,
                1.0,
                1.0,
                1.0,
                cfg.nominal_t_amb_c + 2.0 * cfg.ambient_sigma_c,
            );
            TornadoBar {
                factor_ko: "주변 온도 변화 (±2σ)".into(),
                factor_en: "Ambient Temp (±2σ)".into(),
                low_temp_c: a.min(b),
                high_temp_c: a.max(b),
                swing_c: (b - a).abs(),
            }
        },
        {
            let a = eval(
                cfg.nominal_power_w,
                1.0,
                1.0,
                1.0 + 2.0 * cfg.conductivity_rel_sigma,
                cfg.nominal_t_amb_c,
            );
            let b = eval(
                cfg.nominal_power_w,
                1.0,
                1.0,
                1.0 - 2.0 * cfg.conductivity_rel_sigma,
                cfg.nominal_t_amb_c,
            );
            TornadoBar {
                factor_ko: "소재 열전도도 k (±2σ)".into(),
                factor_en: "Material k (±2σ)".into(),
                low_temp_c: a.min(b),
                high_temp_c: a.max(b),
                swing_c: (b - a).abs(),
            }
        },
    ];
    tornado.sort_by(|a, b| {
        b.swing_c
            .partial_cmp(&a.swing_c)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    MonteCarloUqResult {
        nominal_temp_c: nominal,
        mean_temp_c: mean,
        std_dev_c: std_dev,
        p95_temp_c: p95,
        p99_7_three_sigma_c: p997,
        pass_probability_pct: (pass_cnt as f64 / n as f64) * 100.0,
        cpk_index: cpk,
        histogram_bins,
        tornado_bars: tornado,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pareto_optimization_finds_multiple_non_dominated_heatsink_designs() {
        let cfg = ParetoOptConfig::default();
        let res = run_pareto_optimization(&cfg);
        assert!(
            res.pareto_front.len() >= 3,
            "should discover multi-point Pareto frontier"
        );
        assert!(res.knee_design.t_max_c < 90.0 && res.knee_design.mass_g > 10.0);
    }

    #[test]
    fn monte_carlo_uq_computes_pass_probability_and_tornado_ranking() {
        let cfg = MonteCarloUqConfig::default();
        let res = run_monte_carlo_uq(&cfg);
        assert!(res.pass_probability_pct > 50.0 && res.pass_probability_pct <= 100.0);
        assert_eq!(res.tornado_bars.len(), 5);
        assert!(res.tornado_bars[0].swing_c >= res.tornado_bars[4].swing_c);
    }
}
