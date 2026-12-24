//! Commercial Design Automation & Uncertainty Quantification:
//! 1. Multi-Objective NSGA-II Pareto Frontier Optimizer (`run_pareto_optimization`):
//!    Simultaneously minimizes Peak Temp `T_max`, Mass `m [g]`, and Pressure Drop `ΔP [Pa]`
//!    across heatsink fin geometry & airflow variables, yielding non-dominated Pareto designs.
//! 2. Monte Carlo Uncertainty Quantification & Tornado Sensitivity (`run_monte_carlo_uq`):
//!    Propagates manufacturing/operating tolerances (TIM, airflow, power, ambient, conductivity)
//!    to compute `3σ/6σ` bounds, Design Pass Probability (%), and Tornado sensitivity rankings.

use serde::{Deserialize, Serialize};

use crate::cfd_channel::{laminar_mean_nusselt, shah_apparent_f_re};
use crate::hx::HeatsinkParams;

// ===========================================================================
// 1. Multi-Objective Pareto Optimizer (NSGA-II Non-Dominated Sorting + Crowding)
// ===========================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParetoOptConfig {
    /// Heat flowing into the base `[W]`, taken as spread evenly over it.
    pub heat_load_w: f64,
    pub t_ambient_c: f64,
    pub max_temp_limit_c: f64,
    pub base_width_mm: f64,
    pub base_length_mm: f64,
    pub fin_count_range: (usize, usize),
    pub fin_height_mm_range: (f64, f64),
    pub fin_thickness_mm_range: (f64, f64),
    pub velocity_m_s_range: (f64, f64),
    /// Designs per generation (`16..=120`).
    pub population_size: usize,
    /// Generations (`6..=60`).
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
    /// The front (flagged) followed by the other designs of the last generation.
    pub all_evaluated: Vec<ParetoDesignPoint>,
    /// Designs no other evaluated design beats, by increasing mass. If nothing meets the limits, the design
    /// that comes closest.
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
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// Smallest manufacturable gap between fins `[m]`.
const MIN_GAP_M: f64 = 0.0012;

/// Clear gap between neighbouring fins `[m]`; negative when they do not fit on the base.
fn fin_gap(cfg: &ParetoOptConfig, fin_count: usize, fin_t_mm: f64) -> f64 {
    let nf = fin_count.max(2) as f64;
    (cfg.base_width_mm - nf * fin_t_mm) * 1e-3 / (nf - 1.0)
}

fn eval_heatsink_design(
    cfg: &ParetoOptConfig,
    fin_count: usize,
    fin_h_mm: f64,
    fin_t_mm: f64,
    vel_m_s: f64,
) -> ParetoDesignPoint {
    let w = cfg.base_width_mm.max(1.0) * 1e-3;
    let l = cfg.base_length_mm.max(1.0) * 1e-3;
    let h = fin_h_mm.max(1e-3) * 1e-3;
    let t = fin_t_mm.max(1e-3) * 1e-3;
    let v = vel_m_s.max(1e-3);
    let t_base = 0.005;
    let k_al = 200.0_f64;
    let rho_al = 2700.0_f64;

    let nf = fin_count.max(2) as f64;
    let gap = fin_gap(cfg, fin_count, fin_t_mm);
    // Overlapping fins are infeasible; the floor only keeps their numbers finite
    let g = gap.max(1e-4);
    let dh = 2.0 * g * h / (g + h);
    let aspect = (g / h).min(h / g);

    // Air properties (~35°C)
    let rho_air = 1.15;
    let mu_air = 1.88e-5;
    let k_air = 0.0268;
    let cp_air = 1007.0;
    let pr = 0.71;

    // Channel acceleration due to fin blockage
    let open_frac = ((nf - 1.0) * g / w).clamp(1e-3, 1.0);
    let u_ch = v / open_frac;
    let re = rho_air * u_ch * dh / mu_air;

    // Developing laminar flow in a rectangular duct (Shah-London, Muzychka-Yovanovich), Petukhov friction
    // and Gnielinski above the transition, linear blend in between
    let f_lam = 4.0 * shah_apparent_f_re(l / (dh * re), aspect) / re;
    let nu_lam = laminar_mean_nusselt(l / (dh * re * pr), pr, aspect);
    let re_t = re.max(3000.0);
    let f_turb = (0.79 * re_t.ln() - 1.64).powi(-2);
    let nu_turb = (f_turb / 8.0) * (re_t - 1000.0) * pr
        / (1.0 + 12.7 * (f_turb / 8.0).sqrt() * (pr.powf(2.0 / 3.0) - 1.0));
    let turbulent = ((re - 2100.0) / 900.0).clamp(0.0, 1.0);
    let f_darcy = f_lam + turbulent * (f_turb - f_lam);
    let nu = nu_lam + turbulent * (nu_turb - nu_lam);
    let h_conv = nu * k_air / dh;

    // Fin efficiency tanh(mL)/(mL)
    let ml = ((2.0 * h_conv / (k_al * t)).sqrt() * h).max(1e-6);
    let eta_fin = ml.tanh() / ml;
    let a_eff = (w - nf * t).max(0.0) * l + eta_fin * nf * 2.0 * h * l;

    // Isothermal base cooled by an air stream that warms up along the channels
    let m_cp = rho_air * v * w * h * cp_air;
    let r_conv = 1.0 / (m_cp * -(-h_conv * a_eff / m_cp).exp_m1());
    let r_cond = t_base / (k_al * w * l) + 0.04; // + TIM interface ~0.04 K/W
    let r_theta = r_conv + r_cond;
    let t_max_c = cfg.t_ambient_c + cfg.heat_load_w * r_theta;

    // Pressure drop (Darcy friction + Kays-London contraction/expansion)
    let kc = 0.42 * (1.0 - open_frac * open_frac);
    let ke = (1.0 - open_frac).powi(2);
    let dp_total = (f_darcy * l / dh + kc + ke) * 0.5 * rho_air * u_ch * u_ch;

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
        feasible: t_max_c <= cfg.max_temp_limit_c && gap >= MIN_GAP_M,
        is_pareto_front: false,
    }
}

/// Whether `a` is at least as good as `b` in every objective and better in one, feasible designs always
/// beating infeasible ones.
fn dominates(a: &ParetoDesignPoint, b: &ParetoDesignPoint) -> bool {
    if a.feasible != b.feasible {
        return a.feasible;
    }
    let (fa, fb) = (objectives(a), objectives(b));
    fa.iter().zip(&fb).all(|(x, y)| x <= y) && fa.iter().zip(&fb).any(|(x, y)| x < y)
}

fn objectives(d: &ParetoDesignPoint) -> [f64; 3] {
    [d.t_max_c, d.mass_g, d.pressure_drop_pa]
}

/// Candidate design with its genes scaled to `0..=1`.
#[derive(Clone)]
struct Individual {
    genes: [f64; 4],
    point: ParetoDesignPoint,
    /// Sum of relative constraint violations, `0` for a feasible design.
    violation: f64,
    rank: usize,
    crowding: f64,
}

impl Individual {
    /// Constrained domination (Deb 2002): among infeasible designs the smaller violation wins.
    fn dominates(&self, other: &Self) -> bool {
        if self.violation > 0.0 || other.violation > 0.0 {
            return self.violation < other.violation;
        }
        dominates(&self.point, &other.point)
    }

    /// Crowded-comparison operator: lower rank first, then the less crowded one.
    fn better(&self, other: &Self) -> bool {
        self.rank < other.rank || (self.rank == other.rank && self.crowding > other.crowding)
    }
}

/// Sorted design ranges and the mapping from genes to designs.
struct DesignSpace<'a> {
    cfg: &'a ParetoOptConfig,
    lo: [f64; 4],
    hi: [f64; 4],
}

impl<'a> DesignSpace<'a> {
    fn new(cfg: &'a ParetoOptConfig) -> Self {
        let d = ParetoOptConfig::default();
        let sorted = |r: (f64, f64), default: (f64, f64), floor: f64| {
            let r = if r.0.is_finite() && r.1.is_finite() {
                r
            } else {
                default
            };
            (r.0.min(r.1).max(floor), r.0.max(r.1).max(floor))
        };
        let (n0, n1) = cfg.fin_count_range;
        let ranges = [
            (n0.min(n1).max(2) as f64, n0.max(n1).max(2) as f64),
            sorted(cfg.fin_height_mm_range, d.fin_height_mm_range, 0.1),
            sorted(cfg.fin_thickness_mm_range, d.fin_thickness_mm_range, 0.05),
            sorted(cfg.velocity_m_s_range, d.velocity_m_s_range, 0.05),
        ];
        Self {
            cfg,
            lo: ranges.map(|r| r.0),
            hi: ranges.map(|r| r.1),
        }
    }

    fn build(&self, genes: [f64; 4]) -> Individual {
        // Every fin count gets an equal share of its gene
        let span = self.hi[0] - self.lo[0];
        let fins = self.lo[0] + (genes[0] * (span + 1.0)).floor().min(span);
        let at = |k: usize| self.lo[k] + genes[k] * (self.hi[k] - self.lo[k]);
        let point = eval_heatsink_design(self.cfg, fins as usize, at(1), at(2), at(3));
        let gap = fin_gap(self.cfg, point.fin_count, point.fin_thickness_mm);
        let allowed = (self.cfg.max_temp_limit_c - self.cfg.t_ambient_c)
            .abs()
            .max(1.0);
        let violation = if point.feasible {
            0.0
        } else {
            // Never zero, whatever the rounding
            ((point.t_max_c - self.cfg.max_temp_limit_c) / allowed).max(0.0)
                + ((MIN_GAP_M - gap) / MIN_GAP_M).max(0.0)
                + 1e-12
        };
        Individual {
            genes,
            point,
            violation,
            rank: 0,
            crowding: 0.0,
        }
    }
}

/// Fast non-dominated sorting: returns the fronts as index lists and stores the ranks.
fn sort_into_fronts(pop: &mut [Individual]) -> Vec<Vec<usize>> {
    let n = pop.len();
    let mut beaten_by = vec![0usize; n];
    let mut beats: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        for j in i + 1..n {
            if pop[i].dominates(&pop[j]) {
                beats[i].push(j);
                beaten_by[j] += 1;
            } else if pop[j].dominates(&pop[i]) {
                beats[j].push(i);
                beaten_by[i] += 1;
            }
        }
    }
    let mut fronts = Vec::new();
    let mut current: Vec<usize> = (0..n).filter(|&i| beaten_by[i] == 0).collect();
    while !current.is_empty() {
        let mut next = Vec::new();
        for &i in &current {
            pop[i].rank = fronts.len();
            for &j in &beats[i] {
                beaten_by[j] -= 1;
                if beaten_by[j] == 0 {
                    next.push(j);
                }
            }
        }
        fronts.push(std::mem::replace(&mut current, next));
    }
    fronts
}

/// Crowding distance within one front: normalised gap between both neighbours, summed over the objectives;
/// the extreme designs of every objective get infinity.
fn assign_crowding(pop: &mut [Individual], front: &[usize]) {
    for &i in front {
        pop[i].crowding = 0.0;
    }
    for m in 0..3 {
        let mut order = front.to_vec();
        let f = |i: usize, pop: &[Individual]| objectives(&pop[i].point)[m];
        order.sort_by(|&a, &b| f(a, pop).total_cmp(&f(b, pop)));
        let (first, last) = (order[0], order[order.len() - 1]);
        let span = f(last, pop) - f(first, pop);
        pop[first].crowding = f64::INFINITY;
        pop[last].crowding = f64::INFINITY;
        if span > 0.0 {
            for w in order.windows(3) {
                pop[w[1]].crowding += (f(w[2], pop) - f(w[0], pop)) / span;
            }
        }
    }
}

/// Keeps the best `size` designs: whole fronts first, the last one thinned out by crowding.
fn select_survivors(mut pop: Vec<Individual>, size: usize) -> Vec<Individual> {
    let fronts = sort_into_fronts(&mut pop);
    let mut keep = Vec::with_capacity(size);
    for mut front in fronts {
        assign_crowding(&mut pop, &front);
        if keep.len() + front.len() > size {
            front.sort_by(|&a, &b| pop[b].crowding.total_cmp(&pop[a].crowding));
            front.truncate(size - keep.len());
        }
        keep.extend(front);
        if keep.len() == size {
            break;
        }
    }
    keep.into_iter().map(|i| pop[i].clone()).collect()
}

/// Simulated binary crossover (`eta = 15`) of one gene pair, kept inside `0..=1`.
fn crossover_gene(a: f64, b: f64, rng: &mut FastRng) -> (f64, f64) {
    let u = rng.next_f64();
    let beta = if u <= 0.5 {
        (2.0 * u).powf(1.0 / 16.0)
    } else {
        (0.5 / (1.0 - u)).powf(1.0 / 16.0)
    };
    let (mean, half) = (0.5 * (a + b), 0.5 * beta * (b - a));
    ((mean - half).clamp(0.0, 1.0), (mean + half).clamp(0.0, 1.0))
}

/// Polynomial mutation (`eta = 20`) of one gene.
fn mutate_gene(x: f64, rng: &mut FastRng) -> f64 {
    let u = rng.next_f64();
    let step = if u < 0.5 {
        (2.0 * u).powf(1.0 / 21.0) - 1.0
    } else {
        1.0 - (2.0 * (1.0 - u)).powf(1.0 / 21.0)
    };
    (x + step).clamp(0.0, 1.0)
}

/// Runs NSGA-II multi-objective evolutionary optimization across `(fin_count, fin_height, fin_thickness, air_velocity)`.
///
/// The returned front is drawn from every design evaluated on the way, so none of its members is beaten by a
/// design the search has seen. Ranges may be given in either order.
pub fn run_pareto_optimization(cfg: &ParetoOptConfig) -> ParetoOptResult {
    let mut rng = FastRng::new(2026_1203);
    let pop_n = cfg.population_size.clamp(16, 120);
    let gens = cfg.generations.clamp(6, 60);
    let space = DesignSpace::new(cfg);

    let first: Vec<Individual> = (0..pop_n)
        .map(|_| space.build([(); 4].map(|_| rng.next_f64())))
        .collect();
    let mut evaluated_count = first.len();
    let mut archive: Vec<Individual> = Vec::new();
    for ind in &first {
        add_to_archive(&mut archive, ind);
    }
    let mut pop = select_survivors(first, pop_n);

    for _ in 0..gens {
        let mut offspring: Vec<Individual> = Vec::with_capacity(pop_n + 1);
        while offspring.len() < pop_n {
            let mut parent = || {
                let mut pick = || (rng.next_f64() * pop.len() as f64) as usize;
                let (a, b) = (&pop[pick()], &pop[pick()]);
                if b.better(a) { b } else { a }.genes
            };
            let (mut g1, mut g2) = (parent(), parent());
            if rng.next_f64() < 0.9 {
                for k in 0..4 {
                    if rng.next_f64() < 0.5 {
                        (g1[k], g2[k]) = crossover_gene(g1[k], g2[k], &mut rng);
                    }
                }
            }
            for genes in [&mut g1, &mut g2] {
                for g in genes.iter_mut() {
                    if rng.next_f64() < 0.25 {
                        *g = mutate_gene(*g, &mut rng);
                    }
                }
                offspring.push(space.build(*genes));
            }
        }
        offspring.truncate(pop_n);
        evaluated_count += offspring.len();
        for ind in &offspring {
            add_to_archive(&mut archive, ind);
        }
        let mut combined = pop;
        combined.extend(offspring);
        pop = select_survivors(combined, pop_n);
    }

    // The archive holds every non-dominated design seen; thin it out evenly to one population
    let mut front: Vec<ParetoDesignPoint> = select_survivors(archive, pop_n)
        .into_iter()
        .map(|i| i.point)
        .collect();
    for d in &mut front {
        d.is_pareto_front = true;
    }
    front.sort_by(|a, b| a.mass_g.total_cmp(&b.mass_g));

    let mut all_evaluated = front.clone();
    all_evaluated.extend(
        pop.into_iter()
            .map(|i| i.point)
            .filter(|d| !front.iter().any(|f| same_design(f, d))),
    );

    // Identify balanced knee design (closest to utopia ideal point in normalized [T, mass, dP] space)
    let (mut best, mut worst) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for d in &front {
        for (k, f) in objectives(d).into_iter().enumerate() {
            best[k] = best[k].min(f);
            worst[k] = worst[k].max(f);
        }
    }
    let distance = |d: &ParetoDesignPoint| -> f64 {
        objectives(d)
            .into_iter()
            .enumerate()
            .map(|(k, f)| ((f - best[k]) / (worst[k] - best[k]).max(1e-3)).powi(2))
            .sum()
    };
    let knee_design = front
        .iter()
        .min_by(|a, b| distance(a).total_cmp(&distance(b)))
        .cloned()
        .unwrap_or_else(|| all_evaluated[0].clone());

    ParetoOptResult {
        all_evaluated,
        pareto_front: front,
        knee_design,
        evaluated_count,
    }
}

fn same_design(a: &ParetoDesignPoint, b: &ParetoDesignPoint) -> bool {
    objectives(a) == objectives(b)
}

/// Adds `new` to the set of non-dominated distinct designs and drops what it beats.
fn add_to_archive(archive: &mut Vec<Individual>, new: &Individual) {
    if archive
        .iter()
        .any(|a| a.dominates(new) || same_design(&a.point, &new.point))
    {
        return;
    }
    archive.retain(|a| !new.dominates(a));
    archive.push(new.clone());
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
    /// Number of random samples (`50..=200000`).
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
    /// `mean + 3 sigma`.
    pub p99_7_three_sigma_c: f64,
    pub pass_probability_pct: f64,
    pub cpk_index: f64,
    pub histogram_bins: Vec<(f64, usize)>,
    pub tornado_bars: Vec<TornadoBar>,
}

/// Quantile `q` of ascending values, linearly interpolated between the neighbouring order statistics.
fn quantile(sorted: &[f64], q: f64) -> f64 {
    let pos = (sorted.len() - 1) as f64 * q.clamp(0.0, 1.0);
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

/// Runs Monte Carlo tolerance propagation (`N` samples) + ±2σ One-At-A-Time Tornado Sensitivity.
pub fn run_monte_carlo_uq(cfg: &MonteCarloUqConfig) -> MonteCarloUqResult {
    let n = cfg.n_samples.clamp(50, 200_000);
    // The TIM is part of the total resistance and cannot exceed it
    let r_tim_nom = cfg.nominal_r_tim_k_w.min(cfg.nominal_r_theta_k_w);
    let r_conv_nom = cfg.nominal_r_theta_k_w - r_tim_nom;
    let eval = |p: f64, tim_mul: f64, air_mul: f64, k_mul: f64, t_amb: f64| -> f64 {
        let r_tim = r_tim_nom * tim_mul.max(0.2);
        let r_conv =
            r_conv_nom * 0.72 / air_mul.max(0.2).powf(0.65) + r_conv_nom * 0.28 / k_mul.max(0.3);
        t_amb + p.max(0.0) * (r_tim + r_conv)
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
    let p95 = quantile(&samples, 0.95);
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

    #[test]
    fn no_design_runs_cooler_than_its_air_flow_allows() {
        // The base cannot be cooler than the air leaving the channels: T >= T_amb + Q / (m cp)
        let cfg = ParetoOptConfig::default();
        let res = run_pareto_optimization(&cfg);
        for d in scan(&cfg).iter().chain(&res.pareto_front) {
            let area = cfg.base_width_mm * d.fin_height_mm * 1e-6;
            let m_cp = 1.2 * d.air_velocity_m_s * area * 1010.0;
            let floor = cfg.t_ambient_c + cfg.heat_load_w / m_cp;
            assert!(
                d.t_max_c > floor,
                "{} fins, H {:.1} mm, {:.2} m/s: {:.1} C below the outlet air at {floor:.1} C",
                d.fin_count,
                d.fin_height_mm,
                d.air_velocity_m_s,
                d.t_max_c
            );
        }
    }

    #[test]
    fn square_channels_follow_shah_london() {
        // 11 fins of 1 mm on 61 mm leave 10 channels of 5 x 5 mm; over 2 m the flow is fully developed.
        // f Re = 4 x 14.227, Nu_T = 2.976 (Shah & London); entrance excess K = 1.43
        let cfg = ParetoOptConfig {
            base_width_mm: 61.0,
            base_length_mm: 2000.0,
            heat_load_w: 1.0,
            ..Default::default()
        };
        let v = 0.8;
        let d = eval_heatsink_design(&cfg, 11, 5.0, 1.0, v);
        let sigma: f64 = 50.0 / 61.0;
        let u = v / sigma;
        let q = 0.5 * 1.15 * u * u;
        let re = 1.15 * u * 0.005 / 1.88e-5;
        let exact = q
            * (4.0 * 14.227 / re * 2.0 / 0.005
                + 1.43
                + 0.42 * (1.0 - sigma * sigma)
                + (1.0 - sigma).powi(2));
        assert!(
            (d.pressure_drop_pa / exact - 1.0).abs() < 0.02,
            "{} Pa, exact {exact} Pa",
            d.pressure_drop_pa
        );
    }

    /// Exhaustive scan of the design space with the same evaluator.
    fn scan(cfg: &ParetoOptConfig) -> Vec<ParetoDesignPoint> {
        let mix = |r: (f64, f64), k: usize, n: usize| r.0 + (r.1 - r.0) * k as f64 / (n - 1) as f64;
        let mut out = Vec::new();
        for fc in cfg.fin_count_range.0..=cfg.fin_count_range.1 {
            for a in 0..9 {
                for b in 0..7 {
                    for c in 0..12 {
                        out.push(eval_heatsink_design(
                            cfg,
                            fc,
                            mix(cfg.fin_height_mm_range, a, 9),
                            mix(cfg.fin_thickness_mm_range, b, 7),
                            mix(cfg.velocity_m_s_range, c, 12),
                        ));
                    }
                }
            }
        }
        out
    }

    #[test]
    fn front_is_non_dominated_distinct_and_close_to_an_exhaustive_scan() {
        let cfg = ParetoOptConfig::default();
        let res = run_pareto_optimization(&cfg);
        let front = &res.pareto_front;
        assert!(front.len() >= 20, "{} points", front.len());
        for (i, a) in front.iter().enumerate() {
            assert!(a.feasible && a.is_pareto_front && a.t_max_c <= cfg.max_temp_limit_c);
            assert!(
                !front
                    .iter()
                    .chain(&res.all_evaluated)
                    .any(|b| dominates(b, a)),
                "point {i} is dominated"
            );
            for b in &front[i + 1..] {
                let same = (a.t_max_c - b.t_max_c).abs() < 1e-9
                    && (a.mass_g - b.mass_g).abs() < 1e-9
                    && (a.pressure_drop_pa - b.pressure_drop_pa).abs() < 1e-9;
                assert!(!same, "duplicate design in the front");
            }
        }
        // Shrinking every objective by 3 % of its range must beat nearly the whole scan
        let all = scan(&cfg);
        let span = |f: fn(&ParetoDesignPoint) -> f64| {
            let v: Vec<f64> = front.iter().map(f).collect();
            v.iter().copied().fold(f64::MIN, f64::max) - v.iter().copied().fold(f64::MAX, f64::min)
        };
        let (dt, dm, dp) = (
            span(|d| d.t_max_c),
            span(|d| d.mass_g),
            span(|d| d.pressure_drop_pa),
        );
        let beaten = front
            .iter()
            .filter(|a| {
                all.iter().any(|b| {
                    b.feasible
                        && b.t_max_c < a.t_max_c - 0.03 * dt
                        && b.mass_g < a.mass_g - 0.03 * dm
                        && b.pressure_drop_pa < a.pressure_drop_pa - 0.03 * dp
                })
            })
            .count();
        assert!(
            beaten == 0,
            "{beaten} of {} beaten by the scan",
            front.len()
        );
        // ... and the front must reach the ends of the trade-off found by the scan
        let best = |v: &mut dyn Iterator<Item = f64>| v.fold(f64::INFINITY, f64::min);
        for (name, f, tol) in [
            (
                "temperature",
                (|d: &ParetoDesignPoint| d.t_max_c) as fn(&ParetoDesignPoint) -> f64,
                1.0,
            ),
            ("mass", |d| d.mass_g, 6.0),
            ("pressure drop", |d| d.pressure_drop_pa, 0.5),
        ] {
            let ours = best(&mut front.iter().map(f));
            let scanned = best(&mut all.iter().filter(|d| d.feasible).map(f));
            assert!(ours < scanned + tol, "{name}: {ours} vs scan {scanned}");
        }
    }

    #[test]
    fn unreachable_limit_returns_the_least_violating_design() {
        let cfg = ParetoOptConfig {
            max_temp_limit_c: 26.0,
            ..Default::default()
        };
        let res = run_pareto_optimization(&cfg);
        assert!(!res.knee_design.feasible);
        let coolest = scan(&cfg)
            .iter()
            .map(|d| d.t_max_c)
            .fold(f64::INFINITY, f64::min);
        assert!(
            res.knee_design.t_max_c < coolest + 0.5,
            "{} C, coolest possible {coolest} C",
            res.knee_design.t_max_c
        );
    }

    #[test]
    fn reversed_or_invalid_ranges_do_not_panic() {
        let d = ParetoOptConfig::default();
        for cfg in [
            ParetoOptConfig {
                fin_count_range: (22, 6),
                ..d.clone()
            },
            ParetoOptConfig {
                fin_height_mm_range: (48.0, 12.0),
                ..d.clone()
            },
            ParetoOptConfig {
                velocity_m_s_range: (f64::NAN, 5.0),
                ..d.clone()
            },
            ParetoOptConfig {
                fin_thickness_mm_range: (0.0, 20.0),
                ..d.clone()
            },
            ParetoOptConfig {
                heat_load_w: 0.0,
                ..d.clone()
            },
            ParetoOptConfig {
                base_width_mm: 0.0,
                ..d
            },
        ] {
            let res = run_pareto_optimization(&cfg);
            assert!(!res.pareto_front.is_empty());
            let k = &res.knee_design;
            assert!(
                k.t_max_c.is_finite() && k.mass_g.is_finite() && k.pressure_drop_pa.is_finite()
            );
        }
        // The order in which a range is given carries no meaning
        let a = run_pareto_optimization(&ParetoOptConfig::default());
        let b = run_pareto_optimization(&ParetoOptConfig {
            fin_height_mm_range: (48.0, 12.0),
            ..Default::default()
        });
        assert_eq!(a.knee_design.fin_count, b.knee_design.fin_count);
        assert_eq!(a.knee_design.t_max_c, b.knee_design.t_max_c);
    }

    #[test]
    fn monte_carlo_moments_and_percentiles_match_the_analytic_distribution() {
        // Only power, TIM and ambient vary: T = Ta + P (R_tim + R_conv) with independent normals, so
        // var T = var Ta + P^2 var R + R^2 var P + var P var R
        let cfg = MonteCarloUqConfig {
            airflow_rel_sigma: 0.0,
            conductivity_rel_sigma: 0.0,
            tim_rel_sigma: 0.10,
            n_samples: 5000,
            ..Default::default()
        };
        let r = run_monte_carlo_uq(&cfg);
        let (p, rt) = (cfg.nominal_power_w, cfg.nominal_r_theta_k_w);
        let (sp, sr) = (
            p * cfg.power_rel_sigma,
            cfg.nominal_r_tim_k_w * cfg.tim_rel_sigma,
        );
        let mean = cfg.nominal_t_amb_c + p * rt;
        let sigma = (cfg.ambient_sigma_c.powi(2)
            + (p * sr).powi(2)
            + (rt * sp).powi(2)
            + (sp * sr).powi(2))
        .sqrt();
        assert!((r.nominal_temp_c - mean).abs() < 1e-9);
        assert!((r.mean_temp_c - mean).abs() < 4.0 * sigma / 5000f64.sqrt());
        assert!((r.std_dev_c / sigma - 1.0).abs() < 0.04);
        assert!((r.p95_temp_c - (mean + 1.6449 * sigma)).abs() < 0.12 * sigma);
        let cpk = (cfg.target_max_temp_c - mean) / (3.0 * sigma);
        assert!((r.cpk_index / cpk - 1.0).abs() < 0.05);
    }

    #[test]
    fn nominal_case_and_sample_count_are_taken_as_given() {
        // R_theta dominated by the TIM: T = Ta + P R_theta must still hold
        let cfg = MonteCarloUqConfig {
            nominal_power_w: 100.0,
            nominal_r_theta_k_w: 0.15,
            nominal_r_tim_k_w: 0.14,
            n_samples: 20_000,
            ..Default::default()
        };
        let r = run_monte_carlo_uq(&cfg);
        assert!(
            (r.nominal_temp_c - 40.0).abs() < 1e-9,
            "{} C",
            r.nominal_temp_c
        );
        let counted: usize = r.histogram_bins.iter().map(|b| b.1).sum();
        assert_eq!(counted, 20_000);
        // Interpolated 95 % quantile of a known sample
        let v: Vec<f64> = (1..=100).map(f64::from).collect();
        assert!((quantile(&v, 0.95) - 95.05).abs() < 1e-9);
        assert_eq!(quantile(&v, 1.0), 100.0);
        assert_eq!(quantile(&[7.0], 0.95), 7.0);
    }
}
