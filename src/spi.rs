//! The spectral-index component fit, GIL-free (DDFacet#56, dropping numba and codex-africanus).
//!
//! `GiveSpectralIndexMap` (WSCMS, WSCMS2 and Hogbom) fits `I(nu) = A(nu) I0 (nu/nu0)^alpha` to the
//! band fluxes of every pixel of the model with `africanus.model.spi.fit_spi_components`, a
//! numba-jitted Gauss-Newton loop.  This is that loop, ported line by line from codex-africanus
//! 0.4.4 (`africanus/model/spi/component_spi.py: _fit_spi_components_impl`, BSD-3-Clause,
//! (c) Rhodes University / SARAO).
//!
//! The port is meant to be bit-for-bit: the same operations in the same order, the sums
//! sequential over the channels, `powf` and `ln` as libm's `pow` and `log` (which is what numba
//! lowers them to; numpy's SIMD kernels need not agree with libm on some hosts, which is why this
//! is not vectorised numpy), no fused multiply-adds, and `np.maximum`'s NaN-propagating rule
//! ([`np_maximum`]).  Components are independent, so rayon over them gives the same bits whatever
//! the thread count.

use rayon::prelude::*;


/// `np.maximum` on floats: a NaN in either argument wins (`f64::max` would ignore it), and on a
/// tie the first argument is returned, as numba's ufunc loop does.
pub fn np_maximum(a: f64, b: f64) -> f64 {
    if a >= b || a.is_nan() {
        a
    } else {
        b
    }
}

/// What [`fit_component`] needs of the whole fit, and of the channels, that does not vary by component.
pub struct Channels<'a> {
    pub weights: &'a [f64],
    /// `freqs / freq0`.
    pub w: Vec<f64>,
    /// `ln(w)`.
    pub ln_w: Vec<f64>,
    pub tol: f64,
    pub maxiter: usize,
    pub mindet: f64,
}

/// Fit one component: `data` and `beam` are its channels, `(alpha, i0)` the initial guess.
/// Returns `[alpha, var(alpha), i0, var(i0)]`.
pub fn fit_component(
    ch: &Channels,
    data: &[f64],
    beam: Option<&[f64]>,
    alpha0: f64,
    i00: f64,
) -> [f64; 4] {
    let dof = (ch.w.len().saturating_sub(2)).max(1) as f64;
    let (mut alpha, mut i0) = (alpha0, i00);
    let (mut eps, mut k) = (1.0, 0);
    let (mut lik, mut hess00, mut hess11, mut det) = (0.0, 0.0, 0.0, 0.0);
    while eps > ch.tol && k < ch.maxiter {
        let (alphap, i0p) = (alpha, i0);
        lik = 0.0;
        hess00 = 0.0;
        let mut hess01 = 0.0;
        hess11 = 0.0;
        let (mut jr0, mut jr1) = (0.0, 0.0);
        for v in 0..ch.w.len() {
            let j1 = beam.map_or(1.0, |b| b[v]) * ch.w[v].powf(alphap);
            let model = i0p * j1;
            let j0 = model * ch.ln_w[v];
            let residual = data[v] - model;
            let (wr, wj0, wj1) = (
                residual * ch.weights[v],
                j0 * ch.weights[v],
                j1 * ch.weights[v],
            );
            lik += wr * residual;
            jr0 += wj0 * residual;
            jr1 += wj1 * residual;
            hess00 += wj0 * j0;
            hess01 += wj0 * j1;
            hess11 += wj1 * j1;
        }
        det = np_maximum(hess00 * hess11 - hess01 * hess01, ch.mindet);
        alpha = alphap + (hess11 * jr0 - hess01 * jr1) / det;
        i0 = i0p + (-hess01 * jr0 + hess00 * jr1) / det;
        eps = np_maximum((alpha - alphap).abs(), (i0 - i0p).abs());
        k += 1;
    }
    [
        alpha,
        hess11 / det * lik / dof,
        i0,
        hess00 / det * lik / dof,
    ]
}

/// Fit every component, in parallel; `out[c]` is `[alpha, var(alpha), i0, var(i0)]` of component `c`.
pub fn fit_components(
    ch: &Channels,
    data: &[f64],
    beam: Option<&[f64]>,
    alphai: &[f64],
    i0i: &[f64],
) -> Vec<[f64; 4]> {
    let nfreq = ch.w.len();
    data.par_chunks(nfreq)
        .enumerate()
        .map(|(c, d)| {
            let b = beam.map(|b| &b[c * nfreq..(c + 1) * nfreq]);
            fit_component(ch, d, b, alphai[c], i0i[c])
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    pub const MINDET: f64 = 1e-12;

    fn channels<'a>(
        weights: &'a [f64],
        freqs: &[f64],
        freq0: f64,
        tol: f64,
        maxiter: usize,
    ) -> Channels<'a> {
        let w: Vec<f64> = freqs.iter().map(|f| f / freq0).collect();
        Channels {
            weights,
            ln_w: w.iter().map(|w| w.ln()).collect(),
            w,
            tol,
            maxiter,
            mindet: MINDET,
        }
    }

    const FREQS: [f64; 5] = [856e6, 970e6, 1080e6, 1284e6, 1400e6];

    /// Hard-coded from africanus 0.4.4 (`fit_spi_components`, numpy entry point), the first
    /// component of the `clean` case of `FastUnitTests/TestSpectralIndexFit.py`: bit for bit.
    #[test]
    fn matches_africanus_on_a_clean_power_law() {
        let data = [
            1.3511473213360858,
            1.1629074186627866,
            1.0222631729406928,
            0.8306024230542328,
            0.7487168021884221,
        ];
        let ch = channels(&[1.0; 5], &FREQS, 1.1e9, 1e-4, 100);
        let fit = fit_component(&ch, &data, None, -0.7, data[2]);
        assert_eq!(
            fit,
            [
                -1.1999999999983864,
                2.198378128600196e-10,
                1.000000000009289,
                7.457603830846142e-12
            ]
        );
    }

    /// `np.maximum` propagates NaN from either side; ties and ordinary values behave like `max`.
    #[test]
    fn np_maximum_propagates_nan() {
        assert!(np_maximum(f64::NAN, 1.0).is_nan());
        assert!(np_maximum(1.0, f64::NAN).is_nan());
        assert_eq!(np_maximum(2.0, 1.0), 2.0);
        assert_eq!(np_maximum(1.0, 2.0), 2.0);
        assert!(np_maximum(0.0, -0.0).is_sign_positive());
        assert!(np_maximum(-0.0, 0.0).is_sign_negative());
    }

    /// With every channel at the reference frequency `ln(w) = 0`, the normal equations are
    /// singular and the determinant is floored: alpha never moves.
    #[test]
    fn singular_normal_equations_hit_mindet() {
        let ch = channels(&[1.0; 3], &[1e9; 3], 1e9, 1e-4, 100);
        let fit = fit_component(&ch, &[1.0, 1.1, 0.9], None, -0.7, 1.0);
        assert_eq!(fit[0], -0.7);
        assert!(fit[1] > 1e9);
    }

    /// A tolerance it cannot reach stops at `maxiter`: one more iteration moves the fit.
    #[test]
    fn maxiter_stops_the_loop() {
        let data = [2.0, 1.0, 0.5, 0.2, 0.1];
        let one = fit_component(
            &channels(&[1.0; 5], &FREQS, 1.1e9, 0.0, 1),
            &data,
            None,
            -0.7,
            1.0,
        );
        let two = fit_component(
            &channels(&[1.0; 5], &FREQS, 1.1e9, 0.0, 2),
            &data,
            None,
            -0.7,
            1.0,
        );
        assert_ne!(one[0], two[0]);
    }

    /// The beam enters as a per-channel factor: all ones is the same as no beam.
    #[test]
    fn unit_beam_is_no_beam() {
        let data = [2.0, 1.5, 1.2, 0.9, 0.8];
        let ch = channels(&[1.0, 2.0, 1.0, 0.5, 1.0], &FREQS, 1.0e9, 1e-4, 100);
        assert_eq!(
            fit_component(&ch, &data, None, -0.7, 1.0),
            fit_component(&ch, &data, Some(&[1.0; 5]), -0.7, 1.0)
        );
    }

    /// Components are independent: the parallel fit equals fitting them one at a time.
    #[test]
    fn parallel_fit_equals_serial() {
        let ncomp = 37;
        let data: Vec<f64> = (0..ncomp * 5)
            .map(|i| 1.0 + ((i * 7919) % 101) as f64 / 50.0)
            .collect();
        let ch = channels(&[1.0; 5], &FREQS, 1.1e9, 1e-5, 100);
        let (alphai, i0i) = (vec![-0.7; ncomp], vec![1.0; ncomp]);
        let par = fit_components(&ch, &data, None, &alphai, &i0i);
        for (c, fit) in par.iter().enumerate() {
            assert_eq!(
                *fit,
                fit_component(&ch, &data[c * 5..(c + 1) * 5], None, -0.7, 1.0)
            );
        }
    }
}
