//! Algebraic multigrid (AMG) preconditioned conjugate gradients for the sparse symmetric
//! M-matrices produced by the finite-volume heat, pressure and topology solvers.
//!
//! Method: double pairwise aggregation along the strongest couplings, Galerkin coarse operators,
//! multi-colour symmetric Gauss-Seidel smoothing and a K-cycle (two flexible-CG steps per coarse
//! level), after Notay, *An aggregation-based algebraic multigrid method*, ETNA 37 (2010).
//! Aggregating along strong couplings keeps the iteration count nearly independent of grid size,
//! conductivity jumps (mineral wool next to copper) and cell aspect ratio (0.1 mm TIM layers).

use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

/// Vectors shorter than this are processed serially: below it, threading costs more than it saves.
const PAR_MIN: usize = 12_000;
/// Rows handled per rayon task.
const CHUNK: usize = 4_096;
/// Coarsest-level size that is factorised directly.
const DIRECT_MAX: usize = 160;
/// A neighbour must carry at least this fraction of a row's strongest coupling to be aggregated.
const STRONG_FRACTION: f64 = 0.25;

/// Borrowed CSR matrix (symmetric, positive definite, diagonal entries included).
#[derive(Clone, Copy)]
pub struct CsrView<'a> {
    pub row_ptr: &'a [usize],
    pub col_idx: &'a [u32],
    pub values: &'a [f64],
}

impl CsrView<'_> {
    pub fn n(&self) -> usize {
        self.row_ptr.len().saturating_sub(1)
    }

    #[inline]
    fn row_dot(&self, i: usize, x: &[f64]) -> f64 {
        let range = self.row_ptr[i]..self.row_ptr[i + 1];
        self.col_idx[range.clone()]
            .iter()
            .zip(&self.values[range])
            .map(|(&j, &v)| v * x[j as usize])
            .sum()
    }

    /// `y = A x`.
    pub fn matvec(&self, x: &[f64], y: &mut [f64]) {
        fill_indexed(y, |i| self.row_dot(i, x));
    }
}

/// Outcome of a preconditioned conjugate-gradient solve.
#[derive(Clone, Debug, Default)]
pub struct PcgOutcome {
    pub iterations: usize,
    /// Final `|b - A x| / |b|`.
    pub rel_residual: f64,
    pub converged: bool,
    /// Relative residual before the first and after every iteration.
    pub history: Vec<f64>,
}

fn fill_indexed(out: &mut [f64], f: impl Fn(usize) -> f64 + Sync) {
    if out.len() >= PAR_MIN {
        out.par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(|(c, chunk)| {
                for (k, v) in chunk.iter_mut().enumerate() {
                    *v = f(c * CHUNK + k);
                }
            });
    } else {
        for (i, v) in out.iter_mut().enumerate() {
            *v = f(i);
        }
    }
}

fn update_indexed(out: &mut [f64], f: impl Fn(usize, f64) -> f64 + Sync) {
    if out.len() >= PAR_MIN {
        out.par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(|(c, chunk)| {
                for (k, v) in chunk.iter_mut().enumerate() {
                    *v = f(c * CHUNK + k, *v);
                }
            });
    } else {
        for (i, v) in out.iter_mut().enumerate() {
            *v = f(i, *v);
        }
    }
}

/// Dot product summed per fixed-size chunk, so the result does not depend on the thread count.
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let chunk_dot = |(x, y): (&[f64], &[f64])| -> f64 { x.iter().zip(y).map(|(p, q)| p * q).sum() };
    if a.len() >= PAR_MIN {
        let parts: Vec<f64> = a
            .par_chunks(CHUNK)
            .zip(b.par_chunks(CHUNK))
            .map(chunk_dot)
            .collect();
        parts.iter().sum()
    } else {
        a.chunks(CHUNK).zip(b.chunks(CHUNK)).map(chunk_dot).sum()
    }
}

/// Square matrix with the diagonal stored apart from the off-diagonal CSR part.
#[derive(Default)]
struct SplitCsr {
    row_ptr: Vec<usize>,
    col: Vec<u32>,
    val: Vec<f64>,
    diag: Vec<f64>,
}

impl SplitCsr {
    fn n(&self) -> usize {
        self.diag.len()
    }

    fn from_view(a: CsrView<'_>) -> Self {
        let n = a.n();
        let mut out = Self {
            row_ptr: Vec::with_capacity(n + 1),
            col: Vec::with_capacity(a.col_idx.len().saturating_sub(n)),
            val: Vec::with_capacity(a.col_idx.len().saturating_sub(n)),
            diag: vec![0.0; n],
        };
        out.row_ptr.push(0);
        for i in 0..n {
            for p in a.row_ptr[i]..a.row_ptr[i + 1] {
                let j = a.col_idx[p] as usize;
                if j == i {
                    out.diag[i] += a.values[p];
                } else if a.values[p] != 0.0 {
                    out.col.push(j as u32);
                    out.val.push(a.values[p]);
                }
            }
            out.row_ptr.push(out.col.len());
        }
        out
    }

    #[inline]
    fn row(&self, i: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let range = self.row_ptr[i]..self.row_ptr[i + 1];
        self.col[range.clone()]
            .iter()
            .zip(&self.val[range])
            .map(|(&j, &v)| (j as usize, v))
    }

    fn matvec(&self, x: &[f64], y: &mut [f64]) {
        fill_indexed(y, |i| {
            self.diag[i] * x[i] + self.row(i).map(|(j, v)| v * x[j]).sum::<f64>()
        });
    }

    /// `out = r - A x`.
    fn residual(&self, r: &[f64], x: &[f64], out: &mut [f64]) {
        fill_indexed(out, |i| {
            r[i] - self.diag[i] * x[i] - self.row(i).map(|(j, v)| v * x[j]).sum::<f64>()
        });
    }

    /// Galerkin product `P^T A P` for the piecewise-constant prolongation given by `agg`.
    fn galerkin(&self, agg: &[u32], n_coarse: usize) -> Self {
        let n = self.n();
        let mut start = vec![0usize; n_coarse + 1];
        for &c in agg {
            start[c as usize + 1] += 1;
        }
        for c in 0..n_coarse {
            start[c + 1] += start[c];
        }
        let mut fill = start.clone();
        let mut members = vec![0u32; n];
        for (i, &c) in agg.iter().enumerate() {
            members[fill[c as usize]] = i as u32;
            fill[c as usize] += 1;
        }

        let mut out = Self {
            row_ptr: Vec::with_capacity(n_coarse + 1),
            col: Vec::with_capacity(self.col.len() / 2),
            val: Vec::with_capacity(self.col.len() / 2),
            diag: vec![0.0; n_coarse],
        };
        out.row_ptr.push(0);
        let mut slot = vec![usize::MAX; n_coarse];
        for c in 0..n_coarse {
            let row_start = out.col.len();
            for &i in &members[start[c]..start[c + 1]] {
                let i = i as usize;
                out.diag[c] += self.diag[i];
                for (j, v) in self.row(i) {
                    let cj = agg[j] as usize;
                    if cj == c {
                        out.diag[c] += v;
                    } else if slot[cj] != usize::MAX && slot[cj] >= row_start {
                        out.val[slot[cj]] += v;
                    } else {
                        slot[cj] = out.col.len();
                        out.col.push(cj as u32);
                        out.val.push(v);
                    }
                }
            }
            out.row_ptr.push(out.col.len());
        }
        out
    }

    /// Pairs every row with its most strongly coupled free neighbour. A row whose strong neighbours
    /// are all taken joins the aggregate of the strongest one (up to three rows), so that the
    /// coarsening does not stall on leftovers. Returns `(aggregate, count)`.
    fn pairwise_aggregate(&self) -> (Vec<u32>, usize) {
        let n = self.n();
        let mut agg = vec![u32::MAX; n];
        let mut size: Vec<u8> = Vec::with_capacity(n / 2);
        for i in 0..n {
            if agg[i] != u32::MAX {
                continue;
            }
            let mut strongest = 0.0_f64;
            let mut free = (0.0_f64, usize::MAX);
            let mut taken = (0.0_f64, usize::MAX);
            for (j, v) in self.row(i) {
                let s = -v;
                strongest = strongest.max(s);
                if agg[j] == u32::MAX {
                    if s > free.0 {
                        free = (s, j);
                    }
                } else if s > taken.0 && size[agg[j] as usize] < 3 {
                    taken = (s, j);
                }
            }
            let limit = STRONG_FRACTION * strongest;
            if free.1 == usize::MAX || free.0 < limit {
                if taken.1 != usize::MAX && taken.0 >= limit {
                    agg[i] = agg[taken.1];
                    size[agg[i] as usize] += 1;
                    continue;
                }
                agg[i] = size.len() as u32;
                size.push(1);
                continue;
            }
            agg[i] = size.len() as u32;
            agg[free.1] = agg[i];
            size.push(2);
        }
        (agg, size.len())
    }

    /// Greedy colouring: returns the colour offsets and the row order (`order[new] = old`).
    fn colour_order(&self) -> (Vec<usize>, Vec<u32>) {
        let n = self.n();
        let mut colour = vec![u8::MAX; n];
        let mut n_colours = 0usize;
        for i in 0..n {
            let mut used = [false; 256];
            for (j, _) in self.row(i) {
                used[colour[j] as usize] = true;
            }
            // `u8::MAX` marks "not coloured yet"; rows here have far fewer than 255 neighbours, and
            // a hypothetical overflow only weakens the smoother, never correctness.
            let c = used[..255].iter().position(|u| !u).unwrap_or(254);
            colour[i] = c as u8;
            n_colours = n_colours.max(c + 1);
        }
        let mut ptr = vec![0usize; n_colours + 1];
        for &c in &colour {
            ptr[c as usize + 1] += 1;
        }
        for c in 0..n_colours {
            ptr[c + 1] += ptr[c];
        }
        let mut fill = ptr.clone();
        let mut order = vec![0u32; n];
        for (i, &c) in colour.iter().enumerate() {
            order[fill[c as usize]] = i as u32;
            fill[c as usize] += 1;
        }
        (ptr, order)
    }

    /// Symmetric permutation (`order[new] = old`, `rank[old] = new`), rows sorted by column.
    fn permuted(&self, order: &[u32], rank: &[u32]) -> Self {
        let n = self.n();
        let mut out = Self {
            row_ptr: Vec::with_capacity(n + 1),
            col: Vec::with_capacity(self.col.len()),
            val: Vec::with_capacity(self.val.len()),
            diag: order.iter().map(|&o| self.diag[o as usize]).collect(),
        };
        out.row_ptr.push(0);
        let mut row: Vec<(u32, f64)> = Vec::new();
        for &o in order {
            row.clear();
            row.extend(self.row(o as usize).map(|(j, v)| (rank[j], v)));
            row.sort_unstable_by_key(|e| e.0);
            out.col.extend(row.iter().map(|e| e.0));
            out.val.extend(row.iter().map(|e| e.1));
            out.row_ptr.push(out.col.len());
        }
        out
    }
}

/// Dense `L D L^T` factorisation of the coarsest operator. Null pivots (pure-Neumann problems)
/// are pinned to zero, which selects one of the equivalent solutions.
struct DenseLdl {
    n: usize,
    l: Vec<f64>,
    inv_d: Vec<f64>,
}

impl DenseLdl {
    fn factor(a: &SplitCsr) -> Self {
        let n = a.n();
        let mut l = vec![0.0; n * n];
        for i in 0..n {
            l[i * n + i] = a.diag[i];
            for (j, v) in a.row(i) {
                l[i * n + j] += v;
            }
        }
        let max_diag = a.diag.iter().fold(0.0_f64, |m, d| m.max(d.abs()));
        let mut d = vec![0.0; n];
        let mut inv_d = vec![0.0; n];
        for j in 0..n {
            let mut dj = l[j * n + j];
            for k in 0..j {
                dj -= l[j * n + k] * l[j * n + k] * d[k];
            }
            if dj > 1e-12 * max_diag {
                d[j] = dj;
                inv_d[j] = 1.0 / dj;
            }
            for i in j + 1..n {
                let mut v = l[i * n + j];
                for k in 0..j {
                    v -= l[i * n + k] * l[j * n + k] * d[k];
                }
                l[i * n + j] = v * inv_d[j];
            }
        }
        Self { n, l, inv_d }
    }

    fn solve(&self, r: &[f64], x: &mut [f64]) {
        let n = self.n;
        for i in 0..n {
            let s: f64 = (0..i).map(|k| self.l[i * n + k] * x[k]).sum();
            x[i] = r[i] - s;
        }
        for (xi, inv) in x.iter_mut().zip(&self.inv_d) {
            *xi *= inv;
        }
        for i in (0..n).rev() {
            let s: f64 = (i + 1..n).map(|k| self.l[k * n + i] * x[k]).sum();
            x[i] -= s;
        }
    }
}

struct Level {
    /// Operator with rows grouped by colour and each row's couplings sorted by column. Rows of one
    /// colour are not coupled to each other.
    a: SplitCsr,
    inv_diag: Vec<f64>,
    /// First coupling of each row that points to a later colour.
    upper: Vec<usize>,
    colour_ptr: Vec<usize>,
    /// Row of the next coarser level that each row belongs to (empty on the coarsest level).
    agg: Vec<u32>,
}

#[derive(Default)]
struct Workspace {
    r: Vec<f64>,
    x: Vec<f64>,
    res: Vec<f64>,
    c: Vec<f64>,
    v: Vec<f64>,
    d: Vec<f64>,
    w: Vec<f64>,
}

impl Level {
    fn new(a: SplitCsr, colour_ptr: Vec<usize>, agg: Vec<u32>) -> Self {
        let mut upper = Vec::with_capacity(a.n());
        for c in colour_ptr.windows(2) {
            for i in c[0]..c[1] {
                let row = &a.col[a.row_ptr[i]..a.row_ptr[i + 1]];
                upper.push(a.row_ptr[i] + row.partition_point(|&j| (j as usize) < c[1]));
            }
        }
        let inv_diag = a
            .diag
            .iter()
            .map(|&d| if d > 0.0 { 1.0 / d } else { 0.0 })
            .collect();
        Self {
            a,
            inv_diag,
            upper,
            colour_ptr,
            agg,
        }
    }

    #[inline]
    fn couple(&self, range: std::ops::Range<usize>, offset: usize, z: &[f64]) -> f64 {
        self.a.col[range.clone()]
            .iter()
            .zip(&self.a.val[range])
            .map(|(&j, &v)| v * z[j as usize - offset])
            .sum()
    }

    /// Forward Gauss-Seidel sweep on `A z = r` from `z = 0`, then `res = r - A z`. Together they
    /// touch every matrix entry once, because the residual only involves later colours.
    fn pre_smooth(&self, r: &[f64], z: &mut [f64], res: &mut [f64]) {
        for c in self.colour_ptr.windows(2) {
            let (s, e) = (c[0], c[1]);
            let (before, rest) = z.split_at_mut(s);
            fill_indexed(&mut rest[..e - s], |k| {
                let i = s + k;
                let lower = self.couple(self.a.row_ptr[i]..self.upper[i], 0, before);
                (r[i] - lower) * self.inv_diag[i]
            });
        }
        fill_indexed(res, |i| {
            -self.couple(self.upper[i]..self.a.row_ptr[i + 1], 0, z)
        });
    }

    /// Backward Gauss-Seidel sweep on `A z = r`, the adjoint of [`Self::pre_smooth`].
    fn post_smooth(&self, r: &[f64], z: &mut [f64]) {
        for c in self.colour_ptr.windows(2).rev() {
            let (s, e) = (c[0], c[1]);
            let (before, rest) = z.split_at_mut(s);
            let (active, after) = rest.split_at_mut(e - s);
            fill_indexed(active, |k| {
                let i = s + k;
                let lower = self.couple(self.a.row_ptr[i]..self.upper[i], 0, before);
                let upper = self.couple(self.upper[i]..self.a.row_ptr[i + 1], e, after);
                (r[i] - lower - upper) * self.inv_diag[i]
            });
        }
    }
}

/// Reusable AMG preconditioner. The hierarchy may be kept while the matrix drifts slightly
/// (nonlinear iterations, time stepping): the outer iteration always uses the current matrix.
pub struct AmgPreconditioner {
    levels: Vec<Level>,
    /// Finest-level row order: `order[new] = old`.
    order: Vec<u32>,
    coarse: Option<DenseLdl>,
    work: Vec<Workspace>,
}

impl AmgPreconditioner {
    pub fn new(a: CsrView<'_>) -> Self {
        let mut levels: Vec<Level> = Vec::new();
        let mut current = SplitCsr::from_view(a);
        let (mut colour_ptr, order) = current.colour_order();
        let mut rank = invert(&order);
        current = current.permuted(&order, &rank);

        while current.n() > DIRECT_MAX && levels.len() < 24 {
            let (first, n1) = current.pairwise_aggregate();
            let half = current.galerkin(&first, n1);
            let (second, n2) = half.pairwise_aggregate();
            if n2 * 10 > current.n() * 9 {
                break; // nothing left worth aggregating
            }
            let next = half.galerkin(&second, n2);
            let (next_ptr, next_order) = next.colour_order();
            rank = invert(&next_order);
            let agg = first
                .iter()
                .map(|&h| rank[second[h as usize] as usize])
                .collect();
            let next = next.permuted(&next_order, &rank);
            levels.push(Level::new(
                std::mem::replace(&mut current, next),
                std::mem::replace(&mut colour_ptr, next_ptr),
                agg,
            ));
        }
        let coarse = (current.n() <= DIRECT_MAX).then(|| DenseLdl::factor(&current));
        levels.push(Level::new(current, colour_ptr, Vec::new()));

        let work = levels
            .iter()
            .map(|l| {
                let n = l.a.n();
                Workspace {
                    r: vec![0.0; n],
                    x: vec![0.0; n],
                    res: vec![0.0; n],
                    c: vec![0.0; n],
                    v: vec![0.0; n],
                    d: vec![0.0; n],
                    w: vec![0.0; n],
                }
            })
            .collect();
        Self {
            levels,
            order,
            coarse,
            work,
        }
    }

    /// Number of grid levels, including the finest.
    pub fn level_count(&self) -> usize {
        self.levels.len()
    }

    /// `z = M^{-1} r`.
    fn apply(&mut self, r: &[f64], z: &mut [f64]) {
        let mut top = std::mem::take(&mut self.work[0]);
        for (dst, &o) in top.r.iter_mut().zip(&self.order) {
            *dst = r[o as usize];
        }
        if self.levels.len() == 1 {
            Self::coarsest(
                &self.levels[0],
                self.coarse.as_ref(),
                &top.r,
                &mut top.x,
                &mut top.res,
                &mut top.c,
                &mut top.v,
            );
        } else {
            let (x, res) = (&mut top.x, &mut top.res);
            Self::two_grid(
                &self.levels,
                self.coarse.as_ref(),
                &mut self.work[1..],
                &top.r,
                x,
                res,
            );
        }
        for (src, &o) in top.x.iter().zip(&self.order) {
            z[o as usize] = *src;
        }
        self.work[0] = top;
    }

    fn coarsest(
        level: &Level,
        direct: Option<&DenseLdl>,
        r: &[f64],
        x: &mut [f64],
        res: &mut [f64],
        corr: &mut [f64],
        tmp: &mut [f64],
    ) {
        if let Some(ldl) = direct {
            ldl.solve(r, x);
            return;
        }
        // Aggregation stalled above the direct-solve size: the rows are nearly decoupled, so a few
        // symmetric sweeps are enough.
        x.fill(0.0);
        for _ in 0..4 {
            // `res` holds the current residual; the sweep leaves its own residual in `tmp`.
            level.a.residual(r, x, res);
            level.pre_smooth(res, corr, tmp);
            level.post_smooth(res, corr);
            update_indexed(x, |i, v| v + corr[i]);
        }
    }

    /// Symmetric two-grid cycle on `levels[0]`; the coarse problem is solved by [`Self::k_cycle`].
    fn two_grid(
        levels: &[Level],
        direct: Option<&DenseLdl>,
        coarse_work: &mut [Workspace],
        r: &[f64],
        z: &mut [f64],
        res: &mut [f64],
    ) {
        let level = &levels[0];
        level.pre_smooth(r, z, res);
        let (head, tail) = coarse_work
            .split_first_mut()
            .expect("a coarser level exists");
        head.r.fill(0.0);
        for (&c, &v) in level.agg.iter().zip(res.iter()) {
            head.r[c as usize] += v;
        }
        Self::k_cycle(&levels[1..], direct, head, tail);
        let xc = &head.x;
        update_indexed(z, |i, v| v + xc[level.agg[i] as usize]);
        level.post_smooth(r, z);
    }

    /// Solves `A x = r` on `levels[0]` (in `ws.r` / `ws.x`) with at most two flexible CG steps.
    fn k_cycle(
        levels: &[Level],
        direct: Option<&DenseLdl>,
        ws: &mut Workspace,
        coarser: &mut [Workspace],
    ) {
        let level = &levels[0];
        if levels.len() == 1 {
            let (x, res) = (&mut ws.x, &mut ws.res);
            Self::coarsest(level, direct, &ws.r, x, res, &mut ws.c, &mut ws.v);
            return;
        }
        let r_norm2 = dot(&ws.r, &ws.r);
        if r_norm2 == 0.0 {
            ws.x.fill(0.0);
            return;
        }
        Self::two_grid(levels, direct, coarser, &ws.r, &mut ws.c, &mut ws.res);
        level.a.matvec(&ws.c, &mut ws.v);
        let rho1 = dot(&ws.c, &ws.v);
        let alpha1 = dot(&ws.c, &ws.r);
        if rho1 <= 0.0 || !rho1.is_finite() {
            ws.x.copy_from_slice(&ws.c);
            return;
        }
        let t1 = alpha1 / rho1;
        let v = &ws.v;
        update_indexed(&mut ws.r, |i, ri| ri - t1 * v[i]);
        if dot(&ws.r, &ws.r) <= 0.0625 * r_norm2 {
            let c = &ws.c;
            fill_indexed(&mut ws.x, |i| t1 * c[i]);
            return;
        }
        Self::two_grid(levels, direct, coarser, &ws.r, &mut ws.d, &mut ws.res);
        level.a.matvec(&ws.d, &mut ws.w);
        let gamma = dot(&ws.d, &ws.v);
        let beta = dot(&ws.d, &ws.w);
        let alpha2 = dot(&ws.d, &ws.r);
        let rho2 = beta - gamma * gamma / rho1;
        let (c, d) = (&ws.c, &ws.d);
        if rho2 <= 0.0 || !rho2.is_finite() {
            fill_indexed(&mut ws.x, |i| t1 * c[i]);
            return;
        }
        let t2 = alpha2 / rho2;
        let t1 = t1 - gamma * t2 / rho1;
        fill_indexed(&mut ws.x, |i| t1 * c[i] + t2 * d[i]);
    }
}

fn invert(order: &[u32]) -> Vec<u32> {
    let mut rank = vec![0u32; order.len()];
    for (new, &old) in order.iter().enumerate() {
        rank[old as usize] = new as u32;
    }
    rank
}

/// Flexible preconditioned conjugate gradients. `apply` computes `z = M^{-1} r`.
pub fn flexible_pcg(
    a: CsrView<'_>,
    b: &[f64],
    x: &mut [f64],
    tol: f64,
    max_iter: usize,
    cancel: Option<&AtomicBool>,
    mut apply: impl FnMut(&[f64], &mut [f64]),
) -> PcgOutcome {
    let n = a.n();
    let mut out = PcgOutcome::default();
    if n == 0 {
        out.converged = true;
        return out;
    }
    let b_norm = dot(b, b).sqrt().max(1e-300);
    let mut ap = vec![0.0; n];
    let mut z = vec![0.0; n];
    let mut p = vec![0.0; n];
    a.matvec(x, &mut ap);
    let mut r: Vec<f64> = b.iter().zip(&ap).map(|(bi, ai)| bi - ai).collect();
    out.rel_residual = dot(&r, &r).sqrt() / b_norm;
    out.history.push(out.rel_residual);
    let mut p_ap = 0.0;
    while out.rel_residual > tol && out.iterations < max_iter {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            break;
        }
        apply(&r, &mut z);
        let beta = if out.iterations == 0 {
            0.0
        } else {
            -dot(&z, &ap) / p_ap
        };
        update_indexed(&mut p, |i, pi| z[i] + beta * pi);
        a.matvec(&p, &mut ap);
        p_ap = dot(&p, &ap);
        if p_ap <= 0.0 || !p_ap.is_finite() {
            break; // exact solution reached, or the matrix is not positive definite
        }
        let alpha = dot(&p, &r) / p_ap;
        update_indexed(x, |i, xi| xi + alpha * p[i]);
        update_indexed(&mut r, |i, ri| ri - alpha * ap[i]);
        out.iterations += 1;
        out.rel_residual = dot(&r, &r).sqrt() / b_norm;
        out.history.push(out.rel_residual);
    }
    out.converged = out.rel_residual <= tol;
    out
}

/// Solves `A x = b` with AMG-preconditioned CG, starting from the given `x`.
pub fn solve_amg_pcg(
    pre: &mut AmgPreconditioner,
    a: CsrView<'_>,
    b: &[f64],
    x: &mut [f64],
    tol: f64,
    max_iter: usize,
    cancel: Option<&AtomicBool>,
) -> PcgOutcome {
    flexible_pcg(a, b, x, tol, max_iter, cancel, |r, z| pre.apply(r, z))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 7-point FVM operator on an `n^3` grid with the given cell conductivities and spacings;
    /// convection on `z = 0` only when `robin` is set.
    fn fvm_matrix(
        n: usize,
        d: [f64; 3],
        k: impl Fn(usize, usize, usize) -> f64,
        robin: f64,
    ) -> (Vec<usize>, Vec<u32>, Vec<f64>) {
        let area = [d[1] * d[2], d[0] * d[2], d[0] * d[1]];
        let stride = [1, n, n * n];
        let (mut ptr, mut col, mut val) = (vec![0], Vec::new(), Vec::new());
        for iz in 0..n {
            for iy in 0..n {
                for ix in 0..n {
                    let c = [ix, iy, iz];
                    let i = ix + iy * n + iz * n * n;
                    let kp = k(ix, iy, iz);
                    let mut diag = if iz == 0 { robin * area[2] } else { 0.0 };
                    let mut row = Vec::new();
                    for a in 0..3 {
                        for up in [false, true] {
                            if (up && c[a] + 1 == n) || (!up && c[a] == 0) {
                                continue;
                            }
                            let mut q = c;
                            q[a] = if up { c[a] + 1 } else { c[a] - 1 };
                            let g = area[a] / (0.5 * d[a] / kp + 0.5 * d[a] / k(q[0], q[1], q[2]));
                            diag += g;
                            let j = if up { i + stride[a] } else { i - stride[a] };
                            row.push((j as u32, -g));
                        }
                    }
                    row.push((i as u32, diag));
                    for (j, v) in row {
                        col.push(j);
                        val.push(v);
                    }
                    ptr.push(col.len());
                }
            }
        }
        (ptr, col, val)
    }

    fn iterations(n: usize, d: [f64; 3], k: impl Fn(usize, usize, usize) -> f64) -> usize {
        let (row_ptr, col_idx, values) = fvm_matrix(n, d, k, 25.0);
        let a = CsrView {
            row_ptr: &row_ptr,
            col_idx: &col_idx,
            values: &values,
        };
        // Manufactured solution, so the error itself is checked and not only the residual.
        let exact: Vec<f64> = (0..a.n()).map(|i| ((i * 37) % 101) as f64 * 0.1).collect();
        let mut b = vec![0.0; a.n()];
        a.matvec(&exact, &mut b);
        let mut x = vec![0.0; a.n()];
        let mut pre = AmgPreconditioner::new(a);
        let out = solve_amg_pcg(&mut pre, a, &b, &mut x, 1e-11, 200, None);
        assert!(out.converged, "residual {:.2e}", out.rel_residual);
        let err = x
            .iter()
            .zip(&exact)
            .map(|(u, v)| (u - v).abs())
            .fold(0.0, f64::max);
        assert!(err < 1e-4, "error {err:.2e}");
        out.iterations
    }

    #[test]
    fn iteration_count_is_nearly_grid_independent() {
        let small = iterations(12, [1e-3; 3], |_, _, _| 10.0);
        let large = iterations(40, [1e-3; 3], |_, _, _| 10.0);
        assert!(large <= 40, "{large} iterations at 64k unknowns");
        assert!(large <= small + 18, "{small} -> {large}");
    }

    #[test]
    fn handles_conductivity_jumps_and_flat_cells() {
        // Copper / mineral-wool checkerboard blocks: a 10^4 jump.
        let jumps = iterations(24, [1e-3; 3], |x, y, z| {
            if (x / 6 + y / 6 + z / 6) % 2 == 0 {
                400.0
            } else {
                0.04
            }
        });
        assert!(jumps <= 60, "{jumps} iterations with conductivity jumps");
        // 0.05 mm thick, 3 mm wide cells: couplings differ by 3600.
        let flat = iterations(24, [3e-3, 3e-3, 5e-5], |_, _, _| 5.0);
        assert!(flat <= 50, "{flat} iterations with flat cells");
    }

    #[test]
    fn consistent_singular_system_is_solved_up_to_a_constant() {
        let (row_ptr, col_idx, values) = fvm_matrix(14, [1e-3; 3], |_, _, _| 2.0, 0.0);
        let a = CsrView {
            row_ptr: &row_ptr,
            col_idx: &col_idx,
            values: &values,
        };
        let n = a.n();
        let mut b = vec![0.0; n];
        b[0] = 1.0;
        b[n - 1] = -1.0;
        let mut x = vec![0.0; n];
        let mut pre = AmgPreconditioner::new(a);
        let out = solve_amg_pcg(&mut pre, a, &b, &mut x, 1e-9, 200, None);
        assert!(out.converged, "residual {:.2e}", out.rel_residual);
        assert!(x[0] > x[n - 1]);
    }

    #[test]
    fn cancellation_stops_the_iteration() {
        let (row_ptr, col_idx, values) = fvm_matrix(12, [1e-3; 3], |_, _, _| 2.0, 10.0);
        let a = CsrView {
            row_ptr: &row_ptr,
            col_idx: &col_idx,
            values: &values,
        };
        let b = vec![1.0; a.n()];
        let mut x = vec![0.0; a.n()];
        let mut pre = AmgPreconditioner::new(a);
        let stop = AtomicBool::new(true);
        let out = solve_amg_pcg(&mut pre, a, &b, &mut x, 1e-9, 200, Some(&stop));
        assert_eq!(out.iterations, 0);
        assert!(!out.converged);
    }
}
