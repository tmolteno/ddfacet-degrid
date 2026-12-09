//! The MultiSlice per-pixel spectral fit, GIL-free (DDFacet#56 Phase 3f).
//!
//! `ClassImageDeconvMachine.DoSpectralFit` (MultiSlice, used by the SSD2 and SSD3 island inits)
//! fits, for every pixel with flux, a spectral model to the pixel's band fluxes with
//! `scipy.optimize.least_squares(GiveResid, x0, args=(F, iFacet))`, all defaults, from a random
//! start.  A major cycle runs 2000-8500 such fits at ~8 ms each, almost all of it scipy and numpy
//! overhead around a four-band model.  This module is the same fit in one call: a port of scipy
//! 1.18.1's `trf_no_bounds` (method `'trf'`, `tr_solver='exact'`, `x_scale=1`, linear loss, the
//! `'2-point'` finite-difference Jacobian) and of what it calls, with the model written out.
//!
//! # What it ports
//!
//! | here                                  | scipy 1.18.1                                      |
//! |---------------------------------------|---------------------------------------------------|
//! | [`trf_no_bounds`]                     | `_lsq/trf.py: trf_no_bounds`                      |
//! | [`approx_jacobian_2point`]            | `_numdiff.py: approx_derivative(method='2-point')`|
//! | [`solve_lsq_trust_region`]            | `_lsq/common.py: solve_lsq_trust_region`          |
//! | [`evaluate_quadratic`]                | `_lsq/common.py: evaluate_quadratic`              |
//! | [`update_tr_radius`]                  | `_lsq/common.py: update_tr_radius`                |
//! | [`check_termination`]                 | `_lsq/common.py: check_termination`               |
//! | [`svd_thin`]                          | `scipy.linalg.svd(full_matrices=False)`           |
//! | [`FacetModel::residual`]              | `GiveResid` + `_BandEvaluator.__call__`           |
//!
//! It is a faithful *algorithm* port, not a bit-for-bit one: scipy's SVD is LAPACK's and its
//! `exp`/`sum` are numpy's SIMD kernels, so the iterates agree to roundoff, and a fit that is
//! ill-conditioned (or sits on a flat ridge) can land elsewhere.  The acceptance gate is metric
//! based (`Tests/GridderHarness/spectral_fit_gate.py`).
//!
//! # The model
//!
//! Per band `b` (channels `k`, constants precomputed in Python by `_BandEvaluator`, so both paths
//! share them exactly: `L[k, n]`, the beam factor `B_k`, `sqW_b`, `sqJ_b`):
//!
//! ```text
//! Exp:    S_k = exp(sum_{n>=1} X[n] L[k,n])      Fit_b = X[0] * sqrt(sum_k B_k S_k^2) / sqW_b / sqJ_b
//! Linear: S_k =     sum_{n>=0} X[n] L[k,n]       Fit_b =        sqrt(sum_k B_k S_k^2) / sqW_b / sqJ_b
//! ```
//!
//! and the residual the fit minimises is `(F - Fit) * max(|X[1] + 0.7|, 1)`.  After the fit,
//! `sum((F - Fit)^2) / sum(F^2) > chi2_cut` zeroes the pixel.
//!
//! # The SVD
//!
//! The trust-region solver needs the SVD of the `nband x norder` Jacobian (4-8 by 2-3).  A
//! one-sided Jacobi iteration ([`svd_thin`]) does it in a few dozen lines with no LAPACK, and
//! for two columns it is a single closed-form rotation.  Singular values come out sorted
//! descending (the order LAPACK returns and `solve_lsq_trust_region` relies on).  The signs of
//! the columns of `U` and `V` are arbitrary, as in LAPACK; the step does not depend on them
//! (`U` and `V` enter only as `V (U^T f / s)`).  Columns of `U` that belong to an exactly zero
//! singular value are left zero: every use multiplies them by that value.
//!
//! # Concurrency
//!
//! Single-threaded inside, no rayon: the island inits already run islands on threads.  The call
//! parses its arrays under the GIL and fits all pixels inside `py.detach`.  The result is a pure
//! function of the inputs.



/// `scipy.optimize._lsq.common.EPS`, `np.finfo(float).eps`.
pub const EPS: f64 = f64::EPSILON;

////////////////////////////////////////////////////////////////////////////////
// Small dense linear algebra

/// A dense row-major `rows x cols` matrix, just enough for the `m x n` Jacobian.
#[derive(Clone, Debug, PartialEq)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub a: Vec<f64>,
}

impl Mat {
    pub fn zeros(rows: usize, cols: usize) -> Mat {
        Mat {
            rows,
            cols,
            a: vec![0.0; rows * cols],
        }
    }

    pub fn identity(n: usize) -> Mat {
        let mut m = Mat::zeros(n, n);
        for i in 0..n {
            m.a[i * n + i] = 1.0;
        }
        m
    }

    pub fn at(&self, i: usize, j: usize) -> f64 {
        self.a[i * self.cols + j]
    }

    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        self.a[i * self.cols + j] = v;
    }

    pub fn transpose(&self) -> Mat {
        let mut t = Mat::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                t.set(j, i, self.at(i, j));
            }
        }
        t
    }

    /// `self * x`.
    pub fn mul_vec(&self, x: &[f64]) -> Vec<f64> {
        (0..self.rows)
            .map(|i| (0..self.cols).map(|j| self.at(i, j) * x[j]).sum())
            .collect()
    }

    /// `self^T * x`.
    pub fn tmul_vec(&self, x: &[f64]) -> Vec<f64> {
        (0..self.cols)
            .map(|j| (0..self.rows).map(|i| self.at(i, j) * x[i]).sum())
            .collect()
    }

    pub fn all_finite(&self) -> bool {
        self.a.iter().all(|v| v.is_finite())
    }
}

pub fn norm(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn norm_inf(x: &[f64]) -> f64 {
    x.iter()
        .fold(0.0, |m, v| if v.abs() > m { v.abs() } else { m })
}

/// Python's `max(a, b)`: `b` only if `b > a`.  (`f64::max` differs when a NaN is involved, and
/// the trust-region code relies on the Python behaviour when it is.)
pub fn pymax(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// A thin SVD `A = U diag(s) V^T`, with `k = min(m, n)`: `U` is `m x k`, `V` is `n x k`.
#[derive(Clone, Debug)]
pub struct Svd {
    pub u: Mat,
    pub s: Vec<f64>,
    pub v: Mat,
}

pub const JACOBI_MAX_SWEEPS: usize = 60;

/// The thin SVD of `a` by one-sided Jacobi (Hestenes): rotate pairs of columns until all are
/// mutually orthogonal; their lengths are the singular values.  Replaces
/// `scipy.linalg.svd(J, full_matrices=False)`; see the module doc for the sign convention and the
/// zero singular values.  For `m < n` it factors the transpose and swaps `U` and `V`.
pub fn svd_thin(a: &Mat) -> Svd {
    if a.rows < a.cols {
        let t = svd_thin(&a.transpose());
        return Svd {
            u: t.v,
            s: t.s,
            v: t.u,
        };
    }
    let (m, n) = (a.rows, a.cols);
    let mut w = a.clone();
    let mut v = Mat::identity(n);
    for _ in 0..JACOBI_MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, 0.0);
                for i in 0..m {
                    let (wp, wq) = (w.at(i, p), w.at(i, q));
                    alpha += wp * wp;
                    beta += wq * wq;
                    gamma += wp * wq;
                }
                if gamma == 0.0 || gamma.abs() <= EPS * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                // The rotation that makes columns p and q orthogonal (Demmel, Applied NLA 5.4).
                let zeta = (beta - alpha) / (2.0 * gamma);
                let sign = if zeta >= 0.0 { 1.0 } else { -1.0 };
                let t = sign / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for mat in [&mut w, &mut v] {
                    for i in 0..mat.rows {
                        let (xp, xq) = (mat.at(i, p), mat.at(i, q));
                        mat.set(i, p, c * xp - s * xq);
                        mat.set(i, q, s * xp + c * xq);
                    }
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let lengths: Vec<f64> = (0..n)
        .map(|j| (0..m).map(|i| w.at(i, j).powi(2)).sum::<f64>().sqrt())
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| lengths[j].total_cmp(&lengths[i]));
    let mut u = Mat::zeros(m, n);
    let mut v_sorted = Mat::zeros(n, n);
    let mut s = Vec::with_capacity(n);
    for (col, &j) in order.iter().enumerate() {
        s.push(lengths[j]);
        for i in 0..m {
            if lengths[j] > 0.0 {
                u.set(i, col, w.at(i, j) / lengths[j]);
            }
        }
        for i in 0..n {
            v_sorted.set(i, col, v.at(i, j));
        }
    }
    Svd { u, s, v: v_sorted }
}

////////////////////////////////////////////////////////////////////////////////
// The trust-region least-squares solver

/// `scipy.optimize._lsq.common.evaluate_quadratic` for one step `s` (no `diag`):
/// `0.5 |J s|^2 + g . s`.
pub fn evaluate_quadratic(j: &Mat, g: &[f64], s: &[f64]) -> f64 {
    let js = j.mul_vec(s);
    0.5 * dot(&js, &js) + dot(s, g)
}

/// `scipy.optimize._lsq.common.update_tr_radius`: the new radius and the actual / predicted
/// reduction ratio.
pub fn update_tr_radius(
    mut delta: f64,
    actual_reduction: f64,
    predicted_reduction: f64,
    step_norm: f64,
    bound_hit: bool,
) -> (f64, f64) {
    let ratio = if predicted_reduction > 0.0 {
        actual_reduction / predicted_reduction
    } else if predicted_reduction == 0.0 && actual_reduction == 0.0 {
        1.0
    } else {
        0.0
    };
    if ratio < 0.25 {
        delta = 0.25 * step_norm;
    } else if ratio > 0.75 && bound_hit {
        delta *= 2.0;
    }
    (delta, ratio)
}

/// `scipy.optimize._lsq.common.check_termination`: scipy's status 2 (`ftol`), 3 (`xtol`) or 4
/// (both), `None` when neither is met.
pub fn check_termination(
    d_f: f64,
    f: f64,
    dx_norm: f64,
    x_norm: f64,
    ratio: f64,
    ftol: f64,
    xtol: f64,
) -> Option<i32> {
    let ftol_satisfied = d_f < ftol * f && ratio > 0.25;
    let xtol_satisfied = dx_norm < xtol * (xtol + x_norm);
    match (ftol_satisfied, xtol_satisfied) {
        (true, true) => Some(4),
        (true, false) => Some(2),
        (false, true) => Some(3),
        (false, false) => None,
    }
}

/// `phi(alpha) = |suf / (s^2 + alpha)| - Delta` and its derivative (`phi_and_derivative`, the
/// inner function of scipy's `solve_lsq_trust_region`).
pub fn phi_and_derivative(alpha: f64, suf: &[f64], s: &[f64], delta: f64) -> (f64, f64) {
    let denom: Vec<f64> = s.iter().map(|si| si * si + alpha).collect();
    let ratios: Vec<f64> = suf.iter().zip(&denom).map(|(a, d)| a / d).collect();
    let p_norm = norm(&ratios);
    let phi = p_norm - delta;
    let sum: f64 = suf
        .iter()
        .zip(&denom)
        .map(|(a, d)| a * a / (d * d * d))
        .sum();
    (phi, -sum / p_norm)
}

/// `scipy.optimize._lsq.common.solve_lsq_trust_region` (Moré's method on one SVD): solves
/// `min |J p + f|` subject to `|p| <= delta`, given `s` and `V` of the SVD of `J (m x n)` and
/// `uf = U^T f`.  Returns the step, the Levenberg-Marquardt `alpha` and the number of Newton
/// iterations (0: the Gauss-Newton step was inside the region).  `rtol = 0.01`, `max_iter = 10`.
pub fn solve_lsq_trust_region(
    n: usize,
    m: usize,
    uf: &[f64],
    s: &[f64],
    v: &Mat,
    delta: f64,
    initial_alpha: f64,
) -> (Vec<f64>, f64, usize) {
    pub const RTOL: f64 = 0.01;
    const MAX_ITER: usize = 10;
    let suf: Vec<f64> = s.iter().zip(uf).map(|(a, b)| a * b).collect();

    // Check if J has full rank and try the Gauss-Newton step.
    let full_rank = m >= n && s[s.len() - 1] > EPS * m as f64 * s[0];
    if full_rank {
        let ufs: Vec<f64> = uf.iter().zip(s).map(|(a, b)| a / b).collect();
        let p: Vec<f64> = v.mul_vec(&ufs).into_iter().map(|x| -x).collect();
        if norm(&p) <= delta {
            return (p, 0.0, 0);
        }
    }

    let mut alpha_upper = norm(&suf) / delta;
    let mut alpha_lower = if full_rank {
        let (phi, phi_prime) = phi_and_derivative(0.0, &suf, s, delta);
        -phi / phi_prime
    } else {
        0.0
    };
    let mut alpha = if !full_rank && initial_alpha == 0.0 {
        pymax(0.001 * alpha_upper, (alpha_lower * alpha_upper).sqrt())
    } else {
        initial_alpha
    };

    let mut n_iter = 0;
    for it in 0..MAX_ITER {
        n_iter = it + 1;
        if alpha < alpha_lower || alpha > alpha_upper {
            alpha = pymax(0.001 * alpha_upper, (alpha_lower * alpha_upper).sqrt());
        }
        let (phi, phi_prime) = phi_and_derivative(alpha, &suf, s, delta);
        if phi < 0.0 {
            alpha_upper = alpha;
        }
        let ratio = phi / phi_prime;
        alpha_lower = pymax(alpha_lower, alpha - ratio);
        alpha -= (phi + delta) * ratio / delta;
        if phi.abs() < RTOL * delta {
            break;
        }
    }

    let w: Vec<f64> = suf
        .iter()
        .zip(s)
        .map(|(a, si)| a / (si * si + alpha))
        .collect();
    let mut p: Vec<f64> = v.mul_vec(&w).into_iter().map(|x| -x).collect();
    // Make the norm of p equal to Delta (p changes only slightly), so it cannot lie outside the
    // trust region.
    let scale = delta / norm(&p);
    p.iter_mut().for_each(|x| *x *= scale);
    (p, alpha, n_iter)
}

/// The relative step of `approx_derivative(method='2-point')`: `sqrt(eps)`.
pub fn fd_rel_step() -> f64 {
    EPS.sqrt()
}

/// `scipy.optimize._numdiff.approx_derivative` with `method='2-point'`, no bounds, the default
/// relative step: column `i` is `(f(x + dx_i e_i) - f0) / dx_i` with
/// `h_i = sqrt(eps) * sign(x_i) * max(1, |x_i|)` (`sign(0) = 1`) and `dx_i = (x_i + h_i) - x_i`.
/// `f0` is the residual at `x`; `fun(x, out)` writes the `m` residuals.
pub fn approx_jacobian_2point<F>(fun: &mut F, x: &[f64], f0: &[f64]) -> Mat
where
    F: FnMut(&[f64], &mut [f64]),
{
    let (m, n) = (f0.len(), x.len());
    let mut jac = Mat::zeros(m, n);
    let mut x1 = x.to_vec();
    let mut f1 = vec![0.0; m];
    for i in 0..n {
        let sign = if x[i] >= 0.0 { 1.0 } else { -1.0 };
        let h = fd_rel_step() * sign * pymax(1.0, x[i].abs());
        x1[i] = x[i] + h;
        let dx = x1[i] - x[i];
        fun(&x1, &mut f1);
        for r in 0..m {
            jac.set(r, i, (f1[r] - f0[r]) / dx);
        }
        x1[i] = x[i];
    }
    jac
}

/// The termination tolerances and evaluation budget (scipy's `ftol`, `xtol`, `gtol`, `max_nfev`).
#[derive(Clone, Copy, Debug)]
pub struct TrfOptions {
    pub ftol: f64,
    pub xtol: f64,
    pub gtol: f64,
    pub max_nfev: usize,
}

impl TrfOptions {
    /// `least_squares`' defaults for `n` variables: 1e-8 each, `max_nfev = 100 n`.
    pub fn scipy_defaults(n: usize) -> TrfOptions {
        TrfOptions {
            ftol: 1e-8,
            xtol: 1e-8,
            gtol: 1e-8,
            max_nfev: 100 * n,
        }
    }
}

/// What `least_squares` would have raised instead of returning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrfError {
    /// `ValueError("Residuals are not finite in the initial point.")`.
    NonFiniteInitial,
    /// The Jacobian has a non-finite entry (scipy's LAPACK SVD fails on it).
    NonFiniteJacobian,
}

/// The result of [`trf_no_bounds`] (scipy's `OptimizeResult`, the fields the callers use).
#[derive(Clone, Debug)]
pub struct TrfResult {
    pub x: Vec<f64>,
    /// Residual evaluations the algorithm asked for (not the Jacobian's).
    pub nfev: usize,
    pub njev: usize,
    /// scipy's status: 0 `max_nfev`, 1 `gtol`, 2 `ftol`, 3 `xtol`, 4 `ftol` and `xtol`.
    pub status: i32,
}

/// `scipy.optimize._lsq.trf.trf_no_bounds` for `tr_solver='exact'`, `x_scale=1`, linear loss and
/// a finite-difference Jacobian: `min 0.5 |fun(x)|^2` from `x0`, where `fun(x, out)` writes
/// the `m` residuals.  `x_scale = 1` makes `d = 1`, so the "hat" variables are the plain ones.
pub fn trf_no_bounds<F>(
    mut fun: F,
    x0: &[f64],
    m: usize,
    opts: &TrfOptions,
) -> Result<TrfResult, TrfError>
where
    F: FnMut(&[f64], &mut [f64]),
{
    let n = x0.len();
    let mut x = x0.to_vec();
    let mut f = vec![0.0; m];
    fun(&x, &mut f);
    if !f.iter().all(|v| v.is_finite()) {
        return Err(TrfError::NonFiniteInitial);
    }
    let mut jac = approx_jacobian_2point(&mut fun, &x, &f);
    if !jac.all_finite() {
        return Err(TrfError::NonFiniteJacobian);
    }
    let mut nfev = 1;
    let mut njev = 1;
    let mut cost = 0.5 * dot(&f, &f);
    let mut g = jac.tmul_vec(&f);

    let mut delta = norm(x0);
    if delta == 0.0 {
        delta = 1.0;
    }
    let mut alpha = 0.0; // "Levenberg-Marquardt" parameter
    let mut termination_status: Option<i32> = None;
    let mut f_new = vec![0.0; m];
    let mut x_new = vec![0.0; n];

    loop {
        if norm_inf(&g) < opts.gtol {
            termination_status = Some(1);
        }
        if termination_status.is_some() || nfev == opts.max_nfev {
            break;
        }

        let svd = svd_thin(&jac);
        let uf = svd.u.tmul_vec(&f);

        let mut actual_reduction = -1.0;
        let mut cost_new = cost;
        while actual_reduction <= 0.0 && nfev < opts.max_nfev {
            let (step, a, _n_iter) =
                solve_lsq_trust_region(n, m, &uf, &svd.s, &svd.v, delta, alpha);
            alpha = a;
            let predicted_reduction = -evaluate_quadratic(&jac, &g, &step);
            for i in 0..n {
                x_new[i] = x[i] + step[i];
            }
            fun(&x_new, &mut f_new);
            nfev += 1;
            let step_norm = norm(&step);

            if !f_new.iter().all(|v| v.is_finite()) {
                delta = 0.25 * step_norm;
                continue;
            }

            // Usual trust-region step quality estimation.
            cost_new = 0.5 * dot(&f_new, &f_new);
            actual_reduction = cost - cost_new;
            let (delta_new, ratio) = update_tr_radius(
                delta,
                actual_reduction,
                predicted_reduction,
                step_norm,
                step_norm > 0.95 * delta,
            );
            termination_status = check_termination(
                actual_reduction,
                cost,
                step_norm,
                norm(&x),
                ratio,
                opts.ftol,
                opts.xtol,
            );
            if termination_status.is_some() {
                break;
            }
            alpha *= delta / delta_new;
            delta = delta_new;
        }

        if actual_reduction > 0.0 {
            x.copy_from_slice(&x_new);
            f.copy_from_slice(&f_new);
            cost = cost_new;
            jac = approx_jacobian_2point(&mut fun, &x, &f);
            njev += 1;
            if !jac.all_finite() {
                return Err(TrfError::NonFiniteJacobian);
            }
            g = jac.tmul_vec(&f);
        }
    }

    Ok(TrfResult {
        x,
        nfev,
        njev,
        status: termination_status.unwrap_or(0),
    })
}

////////////////////////////////////////////////////////////////////////////////
// The spectral model and the per-pixel fit

/// The fit of all pixels, grouped by facet: the constants `_BandEvaluator` caches.
///
/// The per-channel `L` constants depend on the frequencies only, so one table serves every
/// facet; the beam factors and the band normalisations are per facet.
pub struct SpectralPlan<'a> {
    pub exp: bool,
    pub norder: usize,
    pub nband: usize,
    /// `nband + 1` offsets into the channel axis of `l` and `beam`.
    pub chan_off: Vec<usize>,
    /// `nchan x norder`, row-major: `log(f / RefFreq)^n` (Exp) or `((f - RefFreq) / RefFreq)^n`.
    pub l: &'a [f64],
    /// `nfac x nchan`.
    pub beam: &'a [f64],
    /// `nfac x nband`: `sqrt(sum BeamFactorWeightSq)` and `sqrt(MeanJonesBand)`.
    pub sq_w: &'a [f64],
    pub sq_j: &'a [f64],
}

/// One facet's view of a [`SpectralPlan`].
pub struct FacetModel<'a> {
    plan: &'a SpectralPlan<'a>,
    beam: &'a [f64],
    sq_w: &'a [f64],
    sq_j: &'a [f64],
}

impl<'a> SpectralPlan<'a> {
    pub fn validate(&self) -> Result<usize, String> {
        let nchan = *self.chan_off.last().ok_or("chan_off is empty")?;
        if self.norder == 0 || self.nband == 0 || self.chan_off.len() != self.nband + 1 {
            return Err(format!(
                "chan_off has {} entries for nband = {}, norder = {}",
                self.chan_off.len(),
                self.nband,
                self.norder
            ));
        }
        if self.chan_off[0] != 0 || self.chan_off.windows(2).any(|w| w[0] > w[1]) {
            return Err("chan_off must start at 0 and not decrease".to_string());
        }
        if self.l.len() != nchan * self.norder {
            return Err(format!(
                "l has {} elements, not nchan * norder = {}",
                self.l.len(),
                nchan * self.norder
            ));
        }
        if nchan == 0 || !self.beam.len().is_multiple_of(nchan) {
            return Err(format!(
                "beam has {} elements, not a multiple of nchan = {nchan}",
                self.beam.len()
            ));
        }
        let nfac = self.beam.len() / nchan;
        if self.sq_w.len() != nfac * self.nband || self.sq_j.len() != nfac * self.nband {
            return Err(format!(
                "sq_w and sq_j must have nfac * nband = {} elements, got {} and {}",
                nfac * self.nband,
                self.sq_w.len(),
                self.sq_j.len()
            ));
        }
        Ok(nfac)
    }

    /// The model of facet `ifac` (call [`SpectralPlan::validate`] first).
    pub fn facet(&'a self, ifac: usize) -> FacetModel<'a> {
        let nchan = self.chan_off[self.nband];
        FacetModel {
            plan: self,
            beam: &self.beam[ifac * nchan..(ifac + 1) * nchan],
            sq_w: &self.sq_w[ifac * self.nband..(ifac + 1) * self.nband],
            sq_j: &self.sq_j[ifac * self.nband..(ifac + 1) * self.nband],
        }
    }
}

impl FacetModel<'_> {
    /// The model flux in every band for the parameter vector `x` (`_BandEvaluator.__call__`).
    pub fn band_fluxes(&self, x: &[f64], out: &mut [f64]) {
        let p = self.plan;
        let first = usize::from(p.exp); // Exp: the n = 0 term is the flux, not part of S
        for (b, flux_b) in out.iter_mut().enumerate().take(p.nband) {
            let mut sum = 0.0;
            for k in p.chan_off[b]..p.chan_off[b + 1] {
                let row = &p.l[k * p.norder..(k + 1) * p.norder];
                let mut s: f64 = (first..p.norder).map(|n| x[n] * row[n]).sum();
                if p.exp {
                    s = s.exp();
                }
                sum += self.beam[k] * (s * s);
            }
            let mut flux = sum.sqrt() / self.sq_w[b];
            flux /= self.sq_j[b];
            if p.exp {
                flux *= x[0];
            }
            *flux_b = flux;
        }
    }

    /// `GiveResid`: `(F - Fit(x)) * max(|x[1] + 0.7|, 1)`.
    pub fn residual(&self, f: &[f64], x: &[f64], out: &mut [f64]) {
        self.band_fluxes(x, out);
        let lambda = pymax((x[1] - (-0.7)).abs(), 1.0);
        for (r, fb) in out.iter_mut().zip(f) {
            *r = (fb - *r) * lambda;
        }
    }

    /// `sum((F - Fit(x))^2) / sum(F^2)`, the Chi2 ratio the cut tests.
    pub fn chi2_ratio(&self, f: &[f64], x: &[f64]) -> f64 {
        let mut fit = vec![0.0; f.len()];
        self.band_fluxes(x, &mut fit);
        let num: f64 = f.iter().zip(&fit).map(|(a, b)| (a - b) * (a - b)).sum();
        let den: f64 = f.iter().map(|a| a * a).sum();
        num / den
    }
}

/// Status codes beyond scipy's 0-4, for pixels whose fit `least_squares` would have raised on.
pub const STATUS_NONFINITE_INITIAL: i32 = -1;
pub const STATUS_NONFINITE_JACOBIAN: i32 = -2;

/// All pixels' results, flat (`x` is `npix x norder`).
#[derive(Debug, Default)]
pub struct PixelFits {
    pub x: Vec<f64>,
    pub chi2: Vec<f64>,
    pub nfev: Vec<i32>,
    pub njev: Vec<i32>,
    pub status: Vec<i32>,
}

/// Fits every pixel: `f` is `npix x nband`, `x0` is `npix x norder`, `facet[i]` the pixel's
/// facet.  A pixel whose Chi2 ratio exceeds `chi2_cut` is zeroed (`chi2_cut = inf` keeps all).
/// A pixel `least_squares` would have raised on is returned as its `x0` with a negative status.
pub fn fit_pixels(
    plan: &SpectralPlan,
    f: &[f64],
    x0: &[f64],
    facet: &[i32],
    chi2_cut: f64,
) -> Result<PixelFits, String> {
    let nfac = plan.validate()?;
    let (n, nband) = (plan.norder, plan.nband);
    if n < 2 {
        return Err("norder must be at least 2: the residual uses X[1]".to_string());
    }
    let npix = facet.len();
    if f.len() != npix * nband || x0.len() != npix * n {
        return Err(format!(
            "f has {} and x0 {} elements, not npix * nband = {} and npix * norder = {}",
            f.len(),
            x0.len(),
            npix * nband,
            npix * n
        ));
    }
    if let Some(bad) = facet.iter().find(|&&i| i < 0 || i as usize >= nfac) {
        return Err(format!(
            "facet index {bad} is outside the {nfac} facets of the table"
        ));
    }
    let models: Vec<FacetModel> = (0..nfac).map(|i| plan.facet(i)).collect();
    let opts = TrfOptions::scipy_defaults(n);
    let mut out = PixelFits::default();
    for i in 0..npix {
        let model = &models[facet[i] as usize];
        let fp = &f[i * nband..(i + 1) * nband];
        let xp = &x0[i * n..(i + 1) * n];
        let fit = trf_no_bounds(|x, r| model.residual(fp, x, r), xp, nband, &opts);
        let (mut x, nfev, njev, status) = match fit {
            Ok(r) => (r.x, r.nfev, r.njev, r.status),
            Err(TrfError::NonFiniteInitial) => (xp.to_vec(), 1, 0, STATUS_NONFINITE_INITIAL),
            Err(TrfError::NonFiniteJacobian) => (xp.to_vec(), 0, 0, STATUS_NONFINITE_JACOBIAN),
        };
        let chi2 = model.chi2_ratio(fp, &x);
        if status >= 0 && chi2 > chi2_cut {
            x.iter_mut().for_each(|v| *v = 0.0);
        }
        out.x.extend_from_slice(&x);
        out.chi2.push(chi2);
        out.nfev.push(nfev as i32);
        out.njev.push(njev as i32);
        out.status.push(status);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn mat(rows: usize, cols: usize, a: &[f64]) -> Mat {
        Mat {
            rows,
            cols,
            a: a.to_vec(),
        }
    }

    /// Deterministic pseudo-random numbers in [-1, 1) (splitmix64), so the tests need no rng.
    fn noise(seed: u64, count: usize) -> Vec<f64> {
        let mut s = seed;
        (0..count)
            .map(|_| {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
            })
            .collect()
    }

    fn reconstruct(svd: &Svd) -> Mat {
        let (m, n, k) = (svd.u.rows, svd.v.rows, svd.s.len());
        let mut a = Mat::zeros(m, n);
        for i in 0..m {
            for j in 0..n {
                a.set(
                    i,
                    j,
                    (0..k)
                        .map(|c| svd.u.at(i, c) * svd.s[c] * svd.v.at(j, c))
                        .sum(),
                );
            }
        }
        a
    }

    fn max_abs_diff(a: &Mat, b: &Mat) -> f64 {
        a.a.iter()
            .zip(&b.a)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    }

    fn assert_orthonormal(m: &Mat, tol: f64) {
        for p in 0..m.cols {
            for q in 0..m.cols {
                let d: f64 = (0..m.rows).map(|i| m.at(i, p) * m.at(i, q)).sum();
                let want = if p == q { 1.0 } else { 0.0 };
                assert!((d - want).abs() < tol, "columns {p},{q}: {d}");
            }
        }
    }

    #[test]
    fn svd_reconstructs_and_is_orthogonal_for_many_shapes() {
        for (m, n) in [
            (4, 1),
            (4, 2),
            (5, 3),
            (6, 4),
            (8, 2),
            (3, 3),
            (2, 4),
            (3, 5),
        ] {
            for seed in 0..5 {
                let a = mat(m, n, &noise(100 * seed + (m * 10 + n) as u64, m * n));
                let svd = svd_thin(&a);
                let k = m.min(n);
                assert_eq!(
                    (svd.u.rows, svd.u.cols, svd.v.rows, svd.v.cols),
                    (m, k, n, k)
                );
                assert!(max_abs_diff(&a, &reconstruct(&svd)) < 1e-13, "{m}x{n}");
                assert_orthonormal(&svd.u, 1e-13);
                assert_orthonormal(&svd.v, 1e-13);
                assert!(
                    svd.s.windows(2).all(|w| w[0] >= w[1]),
                    "descending: {:?}",
                    svd.s
                );
            }
        }
    }

    #[test]
    fn svd_known_singular_values() {
        // diag(3, 4) padded: singular values 4, 3.
        let svd = svd_thin(&mat(3, 2, &[3.0, 0.0, 0.0, 4.0, 0.0, 0.0]));
        assert!((svd.s[0] - 4.0).abs() < 1e-15 && (svd.s[1] - 3.0).abs() < 1e-15);
        // [[1,1],[1,1]] has singular values 2, 0.
        let svd = svd_thin(&mat(2, 2, &[1.0, 1.0, 1.0, 1.0]));
        assert!((svd.s[0] - 2.0).abs() < 1e-14 && svd.s[1].abs() < 1e-14);
    }

    #[test]
    fn svd_rank_deficient_reconstructs() {
        // Column 2 = 2 * column 1; and an all-zero column.
        let a = mat(
            4,
            3,
            &[1.0, 2.0, 0.0, 2.0, 4.0, 0.0, -1.0, -2.0, 0.0, 0.5, 1.0, 0.0],
        );
        let svd = svd_thin(&a);
        assert!(max_abs_diff(&a, &reconstruct(&svd)) < 1e-14);
        assert!(svd.s[1] < 1e-14 && svd.s[2] == 0.0);
        assert_orthonormal(&svd.v, 1e-14);
        let zero = svd_thin(&Mat::zeros(3, 2));
        assert_eq!(zero.s, vec![0.0, 0.0]);
        assert!(zero.u.a.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn svd_two_columns_is_one_rotation() {
        // Two columns converge in one rotation; a second sweep finds them orthogonal.
        let a = mat(5, 2, &noise(7, 10));
        let svd = svd_thin(&a);
        assert!(max_abs_diff(&a, &reconstruct(&svd)) < 1e-15 * 10.0);
    }

    #[test]
    fn trust_region_gauss_newton_inside_region() {
        // J = diag(2, 1) (m = n = 2), f = (2, 3): Gauss-Newton step is -(1, 3), norm sqrt(10).
        let j = mat(2, 2, &[2.0, 0.0, 0.0, 1.0]);
        let svd = svd_thin(&j);
        let f = [2.0, 3.0];
        let uf = svd.u.tmul_vec(&f);
        let (p, alpha, it) = solve_lsq_trust_region(2, 2, &uf, &svd.s, &svd.v, 10.0, 0.0);
        assert_eq!((alpha, it), (0.0, 0));
        assert!((p[0] + 1.0).abs() < 1e-14 && (p[1] + 3.0).abs() < 1e-14);
    }

    #[test]
    fn trust_region_boundary_step_has_norm_delta() {
        let j = mat(2, 2, &[2.0, 0.0, 0.0, 1.0]);
        let svd = svd_thin(&j);
        let f = [2.0, 3.0];
        let uf = svd.u.tmul_vec(&f);
        let delta = 1.0;
        let (p, alpha, it) = solve_lsq_trust_region(2, 2, &uf, &svd.s, &svd.v, delta, 0.0);
        assert!(it > 0 && alpha > 0.0);
        assert!((norm(&p) - delta).abs() < 1e-14);
        // (J^T J + alpha I) p ~ -J^T f up to the 1 % tolerance of the root finder: the step
        // points the way of the regularised solution.
        let g = j.tmul_vec(&f);
        let reg = [(4.0 + alpha) * p[0] + g[0], (1.0 + alpha) * p[1] + g[1]];
        assert!(norm(&reg) < 0.05 * norm(&g), "{reg:?}");
    }

    #[test]
    fn trust_region_rank_deficient_has_no_gauss_newton() {
        // J = [[1, 1]] has rank 1 (m < n): the step is on the boundary, along -J^T f.
        let j = mat(1, 2, &[1.0, 1.0]);
        let svd = svd_thin(&j);
        let uf = svd.u.tmul_vec(&[2.0]);
        let (p, _, it) = solve_lsq_trust_region(2, 1, &uf, &svd.s, &svd.v, 0.5, 0.0);
        assert!(it > 0);
        assert!((norm(&p) - 0.5).abs() < 1e-14);
        assert!((p[0] - p[1]).abs() < 1e-14 && p[0] < 0.0);
    }

    #[test]
    fn quadratic_radius_and_termination() {
        let j = mat(2, 2, &[1.0, 0.0, 0.0, 2.0]);
        // 0.5 * (1 + 4) + (1 + 1) = 4.5 for s = (1, 1), g = (1, 1).
        assert_eq!(evaluate_quadratic(&j, &[1.0, 1.0], &[1.0, 1.0]), 4.5);
        assert_eq!(update_tr_radius(1.0, 0.1, 1.0, 0.5, true), (0.125, 0.1));
        assert_eq!(update_tr_radius(1.0, 0.9, 1.0, 1.0, true), (2.0, 0.9));
        assert_eq!(update_tr_radius(1.0, 0.9, 1.0, 1.0, false), (1.0, 0.9));
        assert_eq!(update_tr_radius(1.0, 0.0, 0.0, 1.0, true).1, 1.0);
        assert_eq!(update_tr_radius(1.0, -1.0, 0.0, 1.0, true).1, 0.0);
        assert_eq!(
            check_termination(1e-12, 1.0, 1.0, 1.0, 0.5, 1e-8, 1e-8),
            Some(2)
        );
        assert_eq!(
            check_termination(1.0, 1.0, 1e-12, 1.0, 0.5, 1e-8, 1e-8),
            Some(3)
        );
        assert_eq!(
            check_termination(1e-12, 1.0, 1e-12, 1.0, 0.5, 1e-8, 1e-8),
            Some(4)
        );
        assert_eq!(
            check_termination(1e-12, 1.0, 1.0, 1.0, 0.1, 1e-8, 1e-8),
            None
        );
    }

    #[test]
    fn jacobian_2point_matches_analytic() {
        // r = (x0 * x1, sin(x0)): J = [[x1, x0], [cos x0, 0]]; includes x = 0 (sign(0) = +1).
        let mut fun = |x: &[f64], r: &mut [f64]| {
            r[0] = x[0] * x[1];
            r[1] = x[0].sin();
        };
        for x in [[0.7, -1.3], [0.0, 2.0], [-30.0, 5.0]] {
            let mut f0 = [0.0; 2];
            fun(&x, &mut f0);
            let j = approx_jacobian_2point(&mut fun, &x, &f0);
            let want = [x[1], x[0], x[0].cos(), 0.0];
            for (a, b) in j.a.iter().zip(want) {
                assert!((a - b).abs() < 1e-5 * (1.0 + b.abs()), "{x:?}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn trf_converges_on_rosenbrock() {
        let fun = |x: &[f64], r: &mut [f64]| {
            r[0] = 10.0 * (x[1] - x[0] * x[0]);
            r[1] = 1.0 - x[0];
        };
        let res = trf_no_bounds(fun, &[-1.2, 1.0], 2, &TrfOptions::scipy_defaults(2)).unwrap();
        assert!(
            (res.x[0] - 1.0).abs() < 1e-6 && (res.x[1] - 1.0).abs() < 1e-6,
            "{:?}",
            res
        );
        let r = [10.0 * (res.x[1] - res.x[0] * res.x[0]), 1.0 - res.x[0]];
        assert!(norm(&r) < 1e-6 && (1..=4).contains(&res.status));
        assert!(res.njev > 1 && res.nfev >= res.njev);
    }

    #[test]
    fn trf_recovers_exponential_fit_and_is_deterministic() {
        // y = a exp(b t): the known optimum (a, b) = (3, -0.8) on noise-free data.
        let t = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0];
        let y: Vec<f64> = t.iter().map(|t| 3.0 * (-0.8_f64 * t).exp()).collect();
        let run = || {
            let fun = |x: &[f64], r: &mut [f64]| {
                for i in 0..t.len() {
                    r[i] = y[i] - x[0] * (x[1] * t[i]).exp();
                }
            };
            trf_no_bounds(fun, &[1.0, 0.0], t.len(), &TrfOptions::scipy_defaults(2)).unwrap()
        };
        let (a, b) = (run(), run());
        assert!(
            (a.x[0] - 3.0).abs() < 1e-6 && (a.x[1] + 0.8).abs() < 1e-6,
            "{a:?}"
        );
        assert_eq!(
            (a.x.clone(), a.status, a.nfev, a.njev),
            (b.x.clone(), b.status, b.nfev, b.njev)
        );
    }

    #[test]
    fn trf_reports_nonfinite_initial_point_and_respects_max_nfev() {
        let nan = |_: &[f64], r: &mut [f64]| r[0] = f64::NAN;
        assert_eq!(
            trf_no_bounds(nan, &[1.0], 1, &TrfOptions::scipy_defaults(1)).unwrap_err(),
            TrfError::NonFiniteInitial
        );
        let fun = |x: &[f64], r: &mut [f64]| {
            r[0] = 10.0 * (x[1] - x[0] * x[0]);
            r[1] = 1.0 - x[0];
        };
        let opts = TrfOptions {
            max_nfev: 3,
            ..TrfOptions::scipy_defaults(2)
        };
        let res = trf_no_bounds(fun, &[-1.2, 1.0], 2, &opts).unwrap();
        assert_eq!((res.status, res.nfev), (0, 3));
    }

    /// A 2-facet, 3-band model (3, 2, 4 channels) with a power-law-like spectrum.
    struct Fixture {
        chan_off: Vec<usize>,
        l: Vec<f64>,
        beam: Vec<f64>,
        sq_w: Vec<f64>,
        sq_j: Vec<f64>,
    }

    fn fixture(norder: usize, exp: bool) -> Fixture {
        let counts = [3usize, 2, 4];
        let mut chan_off = vec![0];
        for c in counts {
            chan_off.push(chan_off.last().unwrap() + c);
        }
        let nchan = chan_off[3];
        let ref_freq = 1.4e9;
        let mut l = Vec::new();
        for k in 0..nchan {
            let f = 1.0e9 + 0.1e9 * k as f64;
            let base = if exp {
                (f / ref_freq).ln()
            } else {
                (f - ref_freq) / ref_freq
            };
            for n in 0..norder {
                l.push(base.powi(n as i32));
            }
        }
        let beam = (0..2 * nchan)
            .map(|i| 1.0 - 0.02 * (i % 5) as f64)
            .collect();
        Fixture {
            chan_off,
            l,
            beam,
            sq_w: vec![1.0, 1.1, 0.9, 1.0, 1.05, 0.95],
            sq_j: vec![1.0; 6],
        }
    }

    fn plan_of(fx: &Fixture, norder: usize, exp: bool) -> SpectralPlan<'_> {
        SpectralPlan {
            exp,
            norder,
            nband: 3,
            chan_off: fx.chan_off.clone(),
            l: &fx.l,
            beam: &fx.beam,
            sq_w: &fx.sq_w,
            sq_j: &fx.sq_j,
        }
    }

    #[test]
    fn model_matches_a_hand_computation() {
        let fx = fixture(2, true);
        let plan = plan_of(&fx, 2, true);
        plan.validate().unwrap();
        let model = plan.facet(1);
        let x = [2.0, -0.7];
        let mut got = [0.0; 3];
        model.band_fluxes(&x, &mut got);
        // Band 1 (channels 3, 4) of facet 1 by hand.
        let nchan = 9;
        let mut sum = 0.0;
        for k in 3..5 {
            let s = (x[1] * fx.l[k * 2 + 1]).exp();
            sum += fx.beam[nchan + k] * s * s;
        }
        let want = sum.sqrt() / fx.sq_w[3 + 1] / fx.sq_j[3 + 1] * x[0];
        assert!((got[1] - want).abs() < 1e-15 * want);
        // The residual is scaled by max(|x1 + 0.7|, 1) = 1 here, and by 2.3 at x1 = -3.0.
        let f = [1.0, 1.0, 1.0];
        let mut r = [0.0; 3];
        model.residual(&f, &x, &mut r);
        assert!((r[1] - (1.0 - got[1])).abs() < 1e-15);
        let x2 = [2.0, -3.0];
        model.band_fluxes(&x2, &mut got);
        model.residual(&f, &x2, &mut r);
        assert!((r[0] - (1.0 - got[0]) * 2.3).abs() < 1e-14);
    }

    #[test]
    fn fit_recovers_known_parameters_for_both_models_and_orders() {
        for (norder, exp) in [(2, true), (3, true), (2, false), (3, false)] {
            let fx = fixture(norder, exp);
            let plan = plan_of(&fx, norder, exp);
            let truth: Vec<f64> = if exp {
                vec![2.5, -0.9, 0.2]
            } else {
                vec![2.5, -0.4, 0.3]
            };
            let truth = &truth[..norder];
            let nfac = 2;
            let mut f = Vec::new();
            for ifac in 0..nfac {
                let mut fit = [0.0; 3];
                plan.facet(ifac).band_fluxes(truth, &mut fit);
                f.extend(fit);
            }
            let facet = [0, 1];
            let x0: Vec<f64> = (0..2 * norder)
                .map(|i| if i % norder == 0 { 1.0 } else { 0.1 })
                .collect();
            let out = fit_pixels(&plan, &f, &x0, &facet, 0.3).unwrap();
            for ifac in 0..nfac {
                // 3 bands cannot pin a 3-parameter model uniquely; require the fit, not the x.
                assert!(
                    out.chi2[ifac] < 1e-12,
                    "norder {norder} exp {exp}: chi2 {}",
                    out.chi2[ifac]
                );
                if norder == 2 {
                    for (i, t) in truth.iter().enumerate() {
                        assert!((out.x[ifac * 2 + i] - t).abs() < 1e-5, "{:?}", out.x);
                    }
                }
                assert!((1..=4).contains(&out.status[ifac]));
            }
            let again = fit_pixels(&plan, &f, &x0, &facet, 0.3).unwrap();
            assert_eq!(out.x, again.x);
        }
    }

    #[test]
    fn chi2_cut_zeroes_a_bad_pixel_and_inf_keeps_it() {
        let fx = fixture(2, true);
        let plan = plan_of(&fx, 2, true);
        // Band fluxes no power law can follow: alternating.
        let f = [1.0, -1.0, 1.0];
        let x0 = [1.0, 0.0];
        let cut = fit_pixels(&plan, &f, &x0, &[0], 0.3).unwrap();
        assert!(cut.chi2[0] > 0.3 && cut.x == vec![0.0, 0.0]);
        let kept = fit_pixels(&plan, &f, &x0, &[0], f64::INFINITY).unwrap();
        assert!(kept.x != vec![0.0, 0.0]);
    }

    #[test]
    fn nonfinite_initial_point_is_a_status_not_a_panic_and_bad_inputs_error() {
        let fx = fixture(2, true);
        let plan = plan_of(&fx, 2, true);
        let out = fit_pixels(&plan, &[1.0, 1.0, 1.0], &[f64::NAN, 0.0], &[0], 0.3).unwrap();
        assert_eq!(out.status, vec![STATUS_NONFINITE_INITIAL]);
        assert!(fit_pixels(&plan, &[1.0, 1.0, 1.0], &[1.0, 0.0], &[2], 0.3).is_err());
        assert!(fit_pixels(&plan, &[1.0, 1.0], &[1.0, 0.0], &[0], 0.3).is_err());
        let one = fixture(1, true);
        assert!(fit_pixels(&plan_of(&one, 1, true), &[1.0, 1.0, 1.0], &[1.0], &[0], 0.3).is_err());
    }
}
