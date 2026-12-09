//! Per-row phase-rotation factor (CorrelationCalculator.h) and the
//! time/frequency decorrelation factors (DecorrelationHelper.cc).

use num_complex::Complex64;

const C_LIGHT: f64 = 299792458.0;

/// exp(i*nu*angle) per channel. In "equidistant" mode the term for the first
/// channel of a row is computed once and then wound forward by the
/// channel-to-channel delta, skipping over flagged channels in as many steps
/// as needed (mirrors CorrectionCalculator::getCorr).
pub struct CorrectionCalculator {
    chan_equidistant: bool,
    current: Complex64,
    dterm: Complex64,
    current_chan: usize,
}

impl CorrectionCalculator {
    #[inline]
    pub fn new(chan_equidistant: bool) -> Self {
        CorrectionCalculator {
            chan_equidistant,
            current: Complex64::new(1.0, 0.0),
            dterm: Complex64::new(1.0, 0.0),
            current_chan: 0,
        }
    }

    /// Reset the winding state; called once per row, as Corrcalc.update()
    /// is in the C++.
    #[inline]
    pub fn reset(&mut self) {
        self.current_chan = usize::MAX;
    }

    #[inline]
    pub fn corr(&mut self, freqs: &[f64], vis_chan: usize, angle: f64) -> Complex64 {
        if !self.chan_equidistant {
            return Complex64::from_polar(1.0, freqs[vis_chan] * angle);
        }
        if self.current_chan == usize::MAX {
            self.current = Complex64::from_polar(1.0, freqs[vis_chan] * angle);
            self.dterm = Complex64::from_polar(1.0, (freqs[1] - freqs[0]) * angle);
            self.current_chan = vis_chan;
        } else {
            // wind forward by as many channels as were skipped (flagged
            // channels never call corr); mirrors the C++ while-loop
            while self.current_chan < vis_chan {
                self.current *= self.dterm;
                self.current_chan += 1;
            }
        }
        self.current
    }
}

/// Sinc-squared decorrelation factors (DecorrelationHelper). The C++ reads
/// the uvw of a block's middle row without any bounds check; here an
/// out-of-range index yields a factor of 1 (documented, safer deviation).
/// The mean frequency of the channels `ch_start..ch_end` of one BDA block: the
/// frequency at which both the gridder and the degridder evaluate the block's
/// decorrelation factor (#171).  One function for both, so the two sides can
/// never differ by a rounding step: a plain left-to-right sum, then one division.
#[inline]
pub fn block_mean_freq(freqs: &[f64], ch_start: usize, ch_end: usize) -> f64 {
    let mut freq_mean: f64 = freqs[ch_start..ch_end].iter().sum();
    freq_mean /= (ch_end - ch_start) as f64;
    freq_mean
}

pub struct Decorrelation<'a> {
    uvw: &'a [f64],
    uvw_dt: Option<&'a [f64]>,
    dt: f64,
    dnu: f64,
    t_smear: bool,
    f_smear: bool,
    l0: f64,
    m0: f64,
}

#[inline]
fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        x.sin() / x
    }
}

/// DDFacet's `LSmearing = [uvw_dt, DT, Dnu, TSmear, FSmear, l0, m0]`, with `S` the
/// `uvw_dt` buffer: a slice in the kernels, a raw pointer in the batch tasks.
pub type LSmearing<S> = (S, f64, f64, bool, bool, f64, f64);

impl<'a> Decorrelation<'a> {
    /// `LSmearing = [uvw_dt, DT, Dnu, TSmear, FSmear, l0, m0]`; an empty
    /// list disables decorrelation entirely.
    pub fn new(
        l_smearing: Option<LSmearing<&'a [f64]>>,
        uvw: &'a [f64],
    ) -> Self {
        match l_smearing {
            None => Decorrelation {
                uvw,
                uvw_dt: None,
                dt: 0.0,
                dnu: 0.0,
                t_smear: false,
                f_smear: false,
                l0: 0.0,
                m0: 0.0,
            },
            Some((uvw_dt, dt, dnu, t_smear, f_smear, l0, m0)) => Decorrelation {
                uvw,
                uvw_dt: Some(uvw_dt),
                dt,
                dnu,
                t_smear,
                f_smear,
                l0,
                m0,
            },
        }
    }

    #[inline]
    pub fn get(&self, nu: f64, idx: usize) -> f64 {
        let n_rows = self.uvw.len() / 3;
        if self.uvw_dt.is_none() || idx >= n_rows {
            return 1.0;
        }
        let n0 = (1.0 - self.l0 * self.l0 - self.m0 * self.m0).sqrt() - 1.0;
        let mut factor = 1.0;
        let (u, v, w) = (self.uvw[3 * idx], self.uvw[3 * idx + 1], self.uvw[3 * idx + 2]);
        if self.f_smear {
            let phase = u * self.l0 + v * self.m0 + w * n0;
            factor *= sinc(std::f64::consts::PI * self.dnu / C_LIGHT * phase);
        }
        if self.t_smear {
            let dt_row = &self.uvw_dt.unwrap()[3 * idx..3 * idx + 3];
            let dphase = (dt_row[0] * self.l0 + dt_row[1] * self.m0 + dt_row[2] * n0) * self.dt;
            factor *= sinc(std::f64::consts::PI * nu / C_LIGHT * dphase);
        }
        factor
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex;

    #[test]
    fn general_mode_matches_polar() {
        let freqs = [1.3e9, 1.4e9, 1.5e9];
        let mut cc = CorrectionCalculator::new(false);
        let want = Complex::from_polar(1.0, 1.4e9 * 0.25);
        assert!((cc.corr(&freqs, 1, 0.25) - want).norm() < 1e-14);
    }

    #[test]
    fn equidistant_winding_skips_flagged_channels() {
        let freqs = [1.0e9, 1.1e9, 1.2e9, 1.3e9];
        let mut cc = CorrectionCalculator::new(true);
        cc.reset();
        let angle = 0.125;
        // channel 0 seeds the state
        let c0 = cc.corr(&freqs, 0, angle);
        assert!((c0 - Complex::from_polar(1.0, 1.0e9 * angle)).norm() < 1e-12);
        // channel 2: two winding steps from 0
        let c2 = cc.corr(&freqs, 2, angle);
        assert!((c2 - Complex::from_polar(1.0, 1.2e9 * angle)).norm() < 1e-12);
        // a fresh row recomputes from its own first channel
        cc.reset();
        let c3 = cc.corr(&freqs, 3, angle);
        assert!((c3 - Complex::from_polar(1.0, 1.3e9 * angle)).norm() < 1e-12);
    }

    #[test]
    fn decorr_disabled_or_out_of_range_is_one() {
        let uvw = [10.0, 20.0, 30.0];
        let d = Decorrelation::new(None, &uvw);
        assert_eq!(d.get(1.4e9, 0), 1.0);

        let uvw_dt = [1.0, 0.0, 0.0];
        let d = Decorrelation::new(Some((&uvw_dt, 2.0, 1e7, true, true, 0.01, -0.02)), &uvw);
        assert_eq!(d.get(1.4e9, 7), 1.0); // out of range: safe factor of 1
        let f = d.get(1.4e9, 0);
        assert!((0.0..=1.0).contains(&f), "sinc factors must be <= 1, got {}", f);
    }

    /// The two smear terms are independent sinc factors, computable longhand:
    /// this pins the frequency and time decorrelation values and their product.
    #[test]
    fn decorrelation_is_the_sinc_product_of_both_smear_terms() {
        let uvw = [10.0, 20.0, 30.0];
        let uvw_dt = [1.0, 0.0, 0.0];
        let d = Decorrelation::new(Some((&uvw_dt, 2.0, 1e7, true, true, 0.01, -0.02)), &uvw);
        let nu = 1.4e9;
        let got = d.get(nu, 0);

        let n0 = (1.0f64 - 0.01 * 0.01 - 0.02 * 0.02).sqrt() - 1.0;
        let sinc = |x: f64| if x == 0.0 { 1.0 } else { x.sin() / x };
        let fphase = 10.0 * 0.01 + 20.0 * (-0.02) + 30.0 * n0;
        let ft = sinc(std::f64::consts::PI * 1e7 / C_LIGHT * fphase);
        let tphase = (1.0 * 0.01 + 0.0 * (-0.02) + 0.0 * n0) * 2.0;
        let tt = sinc(std::f64::consts::PI * nu / C_LIGHT * tphase);

        assert!((got - ft * tt).abs() < 1e-12, "got {} want {}", got, ft * tt);
        assert!(ft < 1.0 && tt < 1.0, "decorrelation can only reduce, got f={} t={}", ft, tt);
    }

    /// With only one smear enabled the other must not contribute (a 1.0 factor).
    #[test]
    fn a_disabled_smear_term_contributes_exactly_one() {
        let uvw = [10.0, 20.0, 30.0];
        let uvw_dt = [1.0, 0.0, 0.0];
        // time smear only
        let d = Decorrelation::new(Some((&uvw_dt, 2.0, 0.0, true, false, 0.01, -0.02)), &uvw);
        let nu = 1.4e9;
        let tt = d.get(nu, 0);
        let n0 = (1.0f64 - 0.01 * 0.01 - 0.02 * 0.02).sqrt() - 1.0;
        let tphase = (1.0 * 0.01 + 0.0 * (-0.02) + 0.0 * n0) * 2.0;
        let sinc = |x: f64| if x == 0.0 { 1.0 } else { x.sin() / x };
        let want_t = sinc(std::f64::consts::PI * nu / C_LIGHT * tphase);
        assert!((tt - want_t).abs() < 1e-12, "got {} want {}", tt, want_t);
        // frequency smear only
        let d = Decorrelation::new(Some((&uvw_dt, 0.0, 1e7, false, true, 0.01, -0.02)), &uvw);
        let fphase = 10.0 * 0.01 + 20.0 * (-0.02) + 30.0 * n0;
        let want_f = sinc(std::f64::consts::PI * 1e7 / C_LIGHT * fphase);
        let ff = d.get(nu, 0);
        assert!((ff - want_f).abs() < 1e-12, "got {} want {}", ff, want_f);
    }

    /// The equidistant winding with a zero channel-to-channel delta never
    /// moves, because `dterm = exp(i*0*angle) = 1`.
    #[test]
    fn equidistant_winding_with_an_equal_first_two_frequencies_does_not_move() {
        let freqs = [1.0e9, 1.0e9, 1.0e9];
        let mut cc = CorrectionCalculator::new(true);
        cc.reset();
        let c0 = cc.corr(&freqs, 0, 0.5);
        let c2 = cc.corr(&freqs, 2, 0.5);
        assert!((c0 - c2).norm() < 1e-15, "dterm = 1 must leave the winding unchanged");
        assert!((c0 - Complex::from_polar(1.0, 1.0e9 * 0.5)).norm() < 1e-12);
    }

}
