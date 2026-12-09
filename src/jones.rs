//! Jones matrix machinery: a faithful port of JonesServer.cc/h (2x2 complex
//! matrices, per-baseline caching, amplitude/phase normalisation, Krigging
//! interpolation). Deliberately free of pyo3 so it can be unit tested; the
//! Python-side extraction into `JonesParams` lives in lib.rs.

use num_complex::{Complex32, Complex64, ComplexFloat};

pub type C64 = Complex64;

/// 2x2 complex matrix, row-major [m00, m01, m10, m11] (mirrors dcMat).
#[derive(Copy, Clone, PartialEq, Debug)]
pub struct Mat2(pub [C64; 4]);

impl Mat2 {
    #[inline]
    pub fn zero() -> Mat2 {
        Mat2([C64::new(0., 0.); 4])
    }
    #[inline]
    pub fn unity() -> Mat2 {
        Mat2([
            C64::new(1., 0.),
            C64::new(0., 0.),
            C64::new(0., 0.),
            C64::new(1., 0.),
        ])
    }
    #[inline]
    pub fn diag(x: C64) -> Mat2 {
        Mat2([x, C64::new(0., 0.), C64::new(0., 0.), x])
    }

    /// matrix product this * b (mirrors Mat::times)
    #[inline]
    pub fn times(&self, b: &Mat2) -> Mat2 {
        let a = &self.0;
        let b = &b.0;
        Mat2([
            a[0] * b[0] + a[1] * b[2],
            a[0] * b[1] + a[1] * b[3],
            a[2] * b[0] + a[3] * b[2],
            a[2] * b[1] + a[3] * b[3],
        ])
    }

    /// conjugate transpose (mirrors Mat::hermitian)
    #[inline]
    pub fn hermitian(&self) -> Mat2 {
        let v = &self.0;
        Mat2([
            v[0].conj(),
            v[2].conj(),
            v[1].conj(),
            v[3].conj(),
        ])
    }

    #[inline]
    pub fn scale(&mut self, lambda: C64) {
        for x in &mut self.0 {
            *x *= lambda;
        }
    }

    #[inline]
    pub fn abs_at(&self, k: usize) -> f64 {
        self.0[k].abs()
    }
}

/// One solution set: killMS direction-dependent gains or an E/beam cube.
#[derive(Clone, Copy, Debug)]
pub struct JonesSet<'a> {
    /// contiguous complex64 buffer, effectively (nt, nd, na, nch, 4)
    pub matrices: &'a [Complex32],
    pub nt: usize,
    pub nd: usize,
    pub na: usize,
    pub nch: usize,
    /// per-row solution time slot
    pub time_map: Option<&'a [i32]>,
    /// per visibility channel -> solution channel
    pub chan_map: &'a [i32],
    /// Linear frequency interpolation (meerkat_imaging#52): per visibility channel `f`,
    /// the Jones is `(1-f) J[chan_map[c]] + f J[chan_map[c]+1]` (`chan_map` then holds the
    /// lower node).  Same length as `chan_map`.  `None` (or empty at the parse sites):
    /// the piecewise-constant `J[chan_map[c]]`, bit for bit as before.  Only ever `Some`
    /// for the beam set; the killMS gains stay piecewise (the solve's parameterisation).
    pub chan_frac: Option<&'a [f32]>,
    pub i_dir: usize,
}

/// Check an interpolation fraction array against its channel map: same length, and the
/// upper node `lo + 1` exists wherever `frac != 0`.
pub fn validate_chan_frac(chan_map: &[i32], frac: &[f32], nch: usize) -> Result<(), String> {
    if frac.len() != chan_map.len() {
        return Err(format!(
            "beam frequency-interpolation fraction has {} channels but the channel map has {}",
            frac.len(),
            chan_map.len()
        ));
    }
    for (c, (&lo, &f)) in chan_map.iter().zip(frac).enumerate() {
        if !f.is_finite() {
            return Err(format!("beam interpolation fraction of channel {} is {}", c, f));
        }
        if lo < 0 || lo as usize >= nch || (f != 0.0 && lo as usize + 1 >= nch) {
            return Err(format!(
                "beam interpolation channel {}: lower node {} (frac {}) needs node {} of {}",
                c, lo, f, lo + 1, nch
            ));
        }
    }
    Ok(())
}

/// `(1-f) a + f b`, element by element.
fn blend(a: &Mat2, b: &Mat2, f: f64) -> Mat2 {
    let mut o = Mat2::zero();
    for k in 0..4 {
        o.0[k] = a.0[k] * (1.0 - f) + b.0[k] * f;
    }
    o
}

/// Everything the JonesServer needs, extracted from the LJones protocol.
pub struct JonesParams<'a> {
    pub kms: Option<JonesSet<'a>>,
    pub beam: Option<JonesSet<'a>>,
    pub a0: &'a [i32],
    pub a1: &'a [i32],
    /// Krigging direction weights
    pub coefs: &'a [f32],
    pub mode_interpolation: i32,
    /// 1 = per-visibility Jones, 2 = per-block mean Jones
    pub bda_jones_mode: i32,
    pub apply_amp: bool,
    pub apply_phase: bool,
    pub do_scale_jones: bool,
    pub calib_error: f64,
    pub re_weight_snr: f64,
    /// parsed but unused: the AlphaReg path is force-disabled in the C++
    /// (`DoApplyAlphaReg=false`) and kept dead here for parity
    #[allow(dead_code)]
    pub alpha_reg: Option<(&'a [f32], usize)>,
    /// mutable normalisation accumulators owned by the caller's arrays
    pub sum_jones: &'a mut [f64],
    pub sum_jones_chan: &'a mut [f64],
    pub wave_length_mean: f64,
}

/// Per-baseline/time/channel Jones state with caching (JonesServer).
pub struct JonesServer<'a> {
    p: JonesParams<'a>,
    // cached Jones products
    j0_beam: Mat2,
    j1_beam: Mat2,
    j0_kms: Mat2,
    j1_kms: Mat2,
    // cache keys
    cur_ant0: i32,
    cur_ant1: i32,
    cur_kms_time: i32,
    cur_kms_chan: i32,
    cur_beam_time: i32,
    cur_beam_chan: i32,
    // public state as in the C++
    pub bb: f64,
    pub weight_vary_jj: f64,
    pub j0: Mat2,
    pub j1: Mat2,
    pub j0h: Mat2,
    pub j1h: Mat2,
}

impl<'a> JonesServer<'a> {
    #[inline]
    pub fn new(p: JonesParams<'a>) -> JonesServer<'a> {
        JonesServer {
            p,
            j0_beam: Mat2::unity(),
            j1_beam: Mat2::unity(),
            j0_kms: Mat2::unity(),
            j1_kms: Mat2::unity(),
            cur_ant0: 0,
            cur_ant1: 0,
            cur_kms_time: -1,
            cur_kms_chan: -1,
            cur_beam_time: -1,
            cur_beam_chan: -1,
            bb: 0.0,
            weight_vary_jj: 1.0,
            j0: Mat2::unity(),
            j1: Mat2::unity(),
            j0h: Mat2::unity(),
            j1h: Mat2::unity(),
        }
    }

    #[inline]
    pub fn bda_jones_mode(&self) -> i32 {
        self.p.bda_jones_mode
    }

    #[inline]
    pub fn sum_jones(&mut self) -> &mut [f64] {
        self.p.sum_jones
    }

    #[inline]
    pub fn sum_jones_chan(&mut self) -> &mut [f64] {
        self.p.sum_jones_chan
    }

    #[inline]
    pub fn reset_counter(&mut self) {
        self.cur_ant0 = -1;
        self.cur_ant1 = -1;
        self.cur_beam_time = -1;
        self.cur_beam_chan = -1;
        self.cur_kms_time = -1;
        self.cur_kms_chan = -1;
    }

    fn fetch(
        &self,
        set: &JonesSet<'a>,
        i_t: usize,
        i_ant: usize,
        i_ch: usize,
    ) -> Result<Mat2, String> {
        give_jones(set, i_t, i_ant, self.p.mode_interpolation, i_ch, self.p.coefs)
    }

    /// Update the cached Jones products for (row, channel). Returns true if
    /// anything changed. Mirrors JonesServer::updateJones, including the
    /// force-disabled AlphaReg path.
    #[inline]
    pub fn update_jones(
        &mut self,
        irow: usize,
        vis_chan: usize,
        uvw: &[f64],
        estimate_weight: bool,
        _do_apply_alpha_reg: bool,
    ) -> Result<bool, String> {
        // The C++ computes DoApplyAlphaReg then immediately overwrites it
        // with `false` -- the alpha-regularisation is dead code there; kept
        // dead here for parity.
        let i_ant0 = *self
            .p
            .a0
            .get(irow)
            .ok_or_else(|| format!("A0 index {} out of range", irow))?;
        let i_ant1 = *self
            .p
            .a1
            .get(irow)
            .ok_or_else(|| format!("A1 index {} out of range", irow))?;

        let baseline_changed = i_ant0 != self.cur_ant0 || i_ant1 != self.cur_ant1;
        let mut some_changed = false;
        self.cur_ant0 = i_ant0;
        self.cur_ant1 = i_ant1;

        // detach the solution sets from `self` to keep the borrow checker
        // happy (they are plain slices, Copy)
        let beam = self.p.beam;
        let kms = self.p.kms;

        if let Some(beam) = beam {
            let i_t = beam
                .time_map
                .and_then(|m| m.get(irow).copied())
                .unwrap_or(0) as usize;
            let lo = *beam
                .chan_map
                .get(vis_chan)
                .ok_or_else(|| format!("beam chan map index {} out of range", vis_chan))?
                as usize;
            // Linear interpolation: the Jones depends on the visibility channel itself,
            // so that is the cache key; piecewise, it is the node.
            let (i_ch, frac) = match beam.chan_frac {
                Some(fr) => {
                    let f = *fr
                        .get(vis_chan)
                        .ok_or_else(|| format!("beam chan frac index {} out of range", vis_chan))?;
                    (vis_chan, f as f64)
                }
                None => (lo, 0.0),
            };
            if baseline_changed
                || self.cur_beam_time != i_t as i32
                || self.cur_beam_chan != i_ch as i32
            {
                let mut j0 = self.fetch(&beam, i_t, i_ant0 as usize, lo)?;
                let mut j1 = self.fetch(&beam, i_t, i_ant1 as usize, lo)?;
                if frac != 0.0 {
                    let j0u = self.fetch(&beam, i_t, i_ant0 as usize, lo + 1)?;
                    let j1u = self.fetch(&beam, i_t, i_ant1 as usize, lo + 1)?;
                    j0 = blend(&j0, &j0u, frac);
                    j1 = blend(&j1, &j1u, frac);
                }
                self.j0_beam = j0;
                self.j1_beam = j1;
                self.cur_beam_time = i_t as i32;
                self.cur_beam_chan = i_ch as i32;
                some_changed = true;
            }
        }

        if let Some(kms) = kms {
            let i_t = kms
                .time_map
                .and_then(|m| m.get(irow).copied())
                .unwrap_or(0) as usize;
            let i_ch = *kms
                .chan_map
                .get(vis_chan)
                .ok_or_else(|| format!("kms chan map index {} out of range", vis_chan))?
                as usize;
            if baseline_changed
                || self.cur_kms_time != i_t as i32
                || self.cur_kms_chan != i_ch as i32
            {
                self.j0_kms = self.fetch(&kms, i_t, i_ant0 as usize, i_ch)?;
                self.j1_kms = self.fetch(&kms, i_t, i_ant1 as usize, i_ch)?;
                // AlphaReg block: dead in the C++ (force-disabled), omitted.

                let (aa, ap, ds, ce, wlm) = (
                    self.p.apply_amp,
                    self.p.apply_phase,
                    self.p.do_scale_jones,
                    self.p.calib_error,
                    self.p.wave_length_mean,
                );
                norm_jones_impl(aa, ap, ds, ce, wlm, &mut self.j0_kms, uvw);
                norm_jones_impl(aa, ap, ds, ce, wlm, &mut self.j1_kms, uvw);
                self.cur_kms_time = i_t as i32;
                self.cur_kms_chan = i_ch as i32;
                some_changed = true;

                if estimate_weight {
                    let nt = kms.nt;
                    let i_t_p1 = if i_t == nt.saturating_sub(1) { i_t } else { i_t + 1 };
                    let i_t_m1 = if i_t == 0 { i_t } else { i_t - 1 };
                    let j0_tp1 = self.fetch(&kms, i_t_p1, i_ant0 as usize, i_ch)?;
                    let j1_tp1 = self.fetch(&kms, i_t_p1, i_ant1 as usize, i_ch)?;
                    let j0_tm1 = self.fetch(&kms, i_t_m1, i_ant0 as usize, i_ch)?;
                    let j1_tm1 = self.fetch(&kms, i_t_m1, i_ant1 as usize, i_ch)?;

                    let abs_dg0 = (j0_tp1.0[0] - self.j0_kms.0[0]).abs()
                        + (j0_tm1.0[0] - self.j0_kms.0[0]).abs();
                    let abs_dg1 = (j1_tp1.0[0] - self.j1_kms.0[0]).abs()
                        + (j1_tm1.0[0] - self.j1_kms.0[0]).abs();
                    let abs_g0 = self.j0_kms.abs_at(0);
                    let abs_g1 = self.j1_kms.abs_at(0);

                    let rij = (abs_g1 * abs_dg0 + abs_g0 * abs_dg1) * self.p.re_weight_snr;
                    self.weight_vary_jj = 1.0 / (1.0 + rij * rij);

                    let abs_g0_3 = self.j0_kms.abs_at(3);
                    let abs_g1_3 = self.j1_kms.abs_at(3);
                    if (abs_g0 * abs_g1 > 2.0) || (abs_g0_3 * abs_g1_3 > 2.0) {
                        self.weight_vary_jj = 0.0;
                    }
                }
            }
        }

        if some_changed {
            self.j0 = Mat2::unity();
            self.j1 = Mat2::unity();
            if beam.is_some() {
                self.j0 = self.j0_beam.times(&self.j0);
                self.j1 = self.j1_beam.times(&self.j1);
            }
            if kms.is_some() {
                self.j0 = self.j0_kms.times(&self.j0);
                self.j1 = self.j1_kms.times(&self.j1);
            }
            let bb = (self.j0.abs_at(0) * self.j1.abs_at(0)
                + self.j0.abs_at(3) * self.j1.abs_at(3))
                / 2.0;
            self.bb = bb * bb;
            self.j0h = self.j0.hermitian();
            self.j1h = self.j1.hermitian();
            return Ok(true);
        }
        Ok(false)
    }
}

fn norm_jones_impl(
    apply_amp: bool,
    apply_phase: bool,
    do_scale_jones: bool,
    calib_error: f64,
    wave_length_mean: f64,
    j: &mut Mat2,
    uvw: &[f64],
) {
    if !apply_amp {
        for x in &mut j.0 {
            let a = x.abs();
            if a != 0.0 {
                *x /= a;
            }
        }
    }
    if !apply_phase {
        for x in &mut j.0 {
            *x = C64::new(x.abs(), 0.0);
        }
    }
    if do_scale_jones {
        let u2 = uvw[0] * uvw[0];
        let v2 = uvw[1] * uvw[1];
        let r2 = (u2 + v2) / (wave_length_mean * wave_length_mean);
        let alpha =
            (-2.0 * std::f64::consts::PI * calib_error * calib_error * r2).exp();
        for x in &mut j.0 {
            let a = x.abs();
            if a != 0.0 {
                *x *= (1.0 - alpha) / a + alpha;
            }
        }
    }
}

/// Mirrors JonesServer::GiveJones. NOTE on Mode 1 ("Krigging"): the C++ loop
/// iterates over directions but never advances the matrix offset inside the
/// loop, so every iteration reads the same (i_dir) matrix. That looks like an
/// upstream bug, but it is replicated here exactly -- a fix must land in the
/// C++ first, with golden outputs regenerated.
pub fn give_jones(
    set: &JonesSet<'_>,
    i_t: usize,
    i_ant: usize,
    mode: i32,
    i_ch_jones: usize,
    coefs: &[f32],
) -> Result<Mat2, String> {
    let (nd, na, nch) = (set.nd, set.na, set.nch);
    let off_j0 = i_t * nd * na * nch * 4
        + set.i_dir * na * nch * 4
        + i_ant * nch * 4
        + i_ch_jones * 4;
    let total = set.matrices.len();
    if off_j0 + 4 > total {
        return Err(format!(
            "Jones matrix index {} (of {}) out of range for t={} ant={} ch={}",
            off_j0, total, i_t, i_ant, i_ch_jones
        ));
    }
    let mut out = Mat2::zero();
    if mode == 0 {
        for (k, o) in out.0.iter_mut().enumerate() {
            let v = set.matrices[off_j0 + k];
            *o = C64::new(v.re as f64, v.im as f64);
        }
    } else if mode == 1 {
        let mut jabs = [0.0f64; 4];
        // C++ bug kept for parity: the offset does not advance with idir
        for idir in 0..nd {
            let coeff = coefs.get(idir).copied().unwrap_or(0.0) as f64;
            if coeff == 0.0 {
                continue;
            }
            for (k, jabs_k) in jabs.iter_mut().enumerate() {
                let v = set.matrices[off_j0 + k];
                let val = C64::new(v.re as f64, v.im as f64);
                let a = val.abs();
                out.0[k] += coeff / a * val;
                *jabs_k += coeff * a;
            }
        }
        for (o, j) in out.0.iter_mut().zip(jabs.iter()) {
            *o *= *j;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex;

    fn c(re: f64, im: f64) -> C64 {
        Complex::new(re, im)
    }

    #[test]
    fn mat2_times_and_hermitian() {
        let a = Mat2([c(1., 2.), c(0., 1.), c(3., 0.), c(0., 0.)]);
        let b = Mat2::unity();
        assert_eq!(a.times(&b), a);

        // (A B)^H == B^H A^H
        let b2 = Mat2([c(0., 1.), c(2., 0.), c(1., 1.), c(0., 3.)]);
        let lhs = a.times(&b2).hermitian();
        let rhs = b2.hermitian().times(&a.hermitian());
        assert_eq!(lhs, rhs);

        // explicit product against hand-computed entries
        let p = a.times(&b2);
        assert_eq!(p.0[0], c(1., 2.) * c(0., 1.) + c(0., 1.) * c(1., 1.));
        assert_eq!(p.0[1], c(1., 2.) * c(2., 0.) + c(0., 1.) * c(0., 3.));
    }

    fn make_set(nd: usize) -> JonesSet<'static> {
        // nt=2, nd, na=3, nch=2 matrices; values encode their coordinates
        let (nt, na, nch) = (2usize, 3usize, 2usize);
        let mut v = Vec::with_capacity(nt * nd * na * nch * 4);
        for t in 0..nt {
            for d in 0..nd {
                for a in 0..na {
                    for ch in 0..nch {
                        for p in 0..4 {
                            v.push(c((t * 1000 + d * 100 + a * 10 + ch) as f64, p as f64));
                        }
                    }
                }
            }
        }
        let leaked: &'static [Complex32] = Box::leak(
            v.into_iter()
                .map(|x| Complex32::new(x.re as f32, x.im as f32))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        );
        JonesSet {
            matrices: leaked,
            nt,
            nd,
            na,
            nch,
            time_map: None,
            chan_map: &[0, 1],
            chan_frac: None,
            i_dir: 1,
        }
    }

    #[test]
    fn give_jones_mode0_offsets() {
        let set = make_set(2);
        // t=1, ant=2, ch=1 -> encoded value 1000+100+20+1 = 1121 (dir offset
        // separately: i_dir=1 -> 100)
        let j = give_jones(&set, 1, 2, 0, 1, &[]).unwrap();
        // off = t*48 + i_dir*24 + ant*8 + ch*4 = 48+24+16+4 = 92, and the
        // generator encodes (t,d,a,ch) = (1,1,2,1) as 1121 at that slot
        assert_eq!(j.0[0].re, 1121.0);
        assert_eq!(j.0[2].im, 2.0); // pol index 2
    }

    #[test]
    fn give_jones_rejects_out_of_range() {
        let set = make_set(2);
        assert!(give_jones(&set, 5, 0, 0, 0, &[]).is_err());
        assert!(give_jones(&set, 0, 99, 0, 0, &[]).is_err());
    }

    #[test]
    fn update_jones_caches_per_baseline() {
        let set = make_set(1);
        let kms = set;
        let a0: &'static [i32] = Box::leak(vec![0, 1].into_boxed_slice());
        let a1: &'static [i32] = Box::leak(vec![1, 2].into_boxed_slice());
        let mut sum_j: &'static mut [f64] = Box::leak(vec![0.0f64; 4].into_boxed_slice());
        let mut sum_jc: &'static mut [f64] = Box::leak(vec![0.0f64; 8].into_boxed_slice());
        let params = JonesParams {
            kms: Some(kms),
            beam: None,
            a0,
            a1,
            coefs: &[],
            mode_interpolation: 0,
            bda_jones_mode: 1,
            apply_amp: true,
            apply_phase: true,
            do_scale_jones: false,
            calib_error: 0.0,
            re_weight_snr: 0.0,
            alpha_reg: None,
            sum_jones: sum_j,
            sum_jones_chan: sum_jc,
            wave_length_mean: 0.21,
        };
        let mut js = JonesServer::new(params);
        js.reset_counter();
        // first call for baseline (0,1) fetches
        assert!(js.update_jones(0, 0, &[0.0; 3], false, false).unwrap());
        // same baseline and channel: cached, no change
        assert!(!js.update_jones(0, 0, &[0.0; 3], false, false).unwrap());
        // different channel refetches (chan cache key)
        assert!(js.update_jones(0, 1, &[0.0; 3], false, false).unwrap());
        // new baseline: fetches
        assert!(js.update_jones(1, 0, &[0.0; 3], false, false).unwrap());
        let _ = &mut sum_j;
        let _ = &mut sum_jc;
    }

    #[test]
    fn norm_jones_phase_makes_real_modulus() {
        let mut j = Mat2([c(3., 4.), c(0., 0.), c(1., 1.), c(0., 2.)]);
        norm_jones_impl(true, false, false, 0.0, 0.21, &mut j, &[0.; 3]);
        assert_eq!(j.0[0], c(5., 0.));
        assert!((j.0[2].re - std::f64::consts::SQRT_2).abs() < 1e-12);
    }

    /// The `norm_jones` paths the kernels call: every (apply_amp, apply_phase)
    /// combination, plus the `do_scale_jones` SNR reweighting.
    #[test]
    fn norm_jones_flags_define_the_amplitude_and_phase_corrections() {
        // both on: nothing is changed (the file's gains pass through)
        let mut j = Mat2([c(3., 4.), c(0., 1.), c(2., 0.), c(-1., -2.)]);
        let original = j;
        norm_jones_impl(true, true, false, 0.0, 0.21, &mut j, &[0.; 3]);
        assert_eq!(j, original, "apply_amp and apply_phase on must leave the gains alone");

        // phase off only: amplitudes kept, phases removed -> real, non-negative
        let mut j = Mat2([c(3., 4.), c(1., 1.), c(2., 0.), c(5., -12.)]);
        norm_jones_impl(true, false, false, 0.0, 0.21, &mut j, &[0.; 3]);
        for x in j.0 {
            assert!(x.im.abs() < 1e-12, "phase off must leave only the real modulus: {}", x);
            assert!(x.re >= 0.0, "modulus must be non-negative: {}", x);
        }
        // the amplitudes survive (3+i4 -> 5, 1+i1 -> sqrt(2), ...)
        assert!((j.0[0].re - 5.0).abs() < 1e-12);
        assert!((j.0[1].re - std::f64::consts::SQRT_2).abs() < 1e-12);

        // amp off only: each element keeps its phase but becomes unit modulus
        let mut j = Mat2([c(3., 4.), c(0., 0.), c(2., 0.), c(-1., -2.)]);
        norm_jones_impl(false, true, false, 0.0, 0.21, &mut j, &[0.; 3]);
        assert!((j.0[0].norm() - 1.0).abs() < 1e-12, "unit modulus: {}", j.0[0]);
        assert!((j.0[0].arg() - c(3., 4.).arg()).abs() < 1e-12, "phase kept: {}", j.0[0]);
        assert_eq!(j.0[1], c(0., 0.), "a zero element must survive the division");
        assert!((j.0[3].norm() - 1.0).abs() < 1e-12);

        // both off: unit modulus and no phase -> the 2x2 identity in real values
        let mut j = Mat2([c(3., 4.), c(0., 0.), c(2., -2.), c(5., 0.)]);
        norm_jones_impl(false, false, false, 0.0, 0.21, &mut j, &[0.; 3]);
        assert!(j.0[1] == c(0., 0.), "a zero element must survive unchanged: {}", j.0[1]);
        // the normalised elements are 1 in real value up to f64 cancellation in
        // the normalisation division (2/sqrt(8) is not exact)
        for (k, x) in j.0.iter().enumerate().filter(|(k, _)| *k != 1) {
            assert!(x.im.abs() < 1e-12, "element {} keeps a phase: {}", k, x);
            assert!((x.re - 1.0).abs() < 1e-12, "element {} must be unit: {}", k, x);
        }
    }

    /// `do_scale_jones` shrinks strong elements toward the calibration-error
    /// floor; with `calib_error = 0` the floor is 1 and the element is untouched.
    #[test]
    fn do_scale_jones_reweights_by_calib_error_and_is_identity_at_zero() {
        let uvw = [1.0, 2.0, 3.0];
        let wlm = 0.21;

        // calib_error == 0: alpha = 1, the factor is exactly 1
        let mut j = Mat2([c(2., 0.), c(0., 0.), c(0., 0.), c(3., 0.)]);
        norm_jones_impl(true, true, true, 0.0, wlm, &mut j, &uvw);
        assert_eq!(j.0[0], c(2., 0.), "calib_error 0 must not move the element");
        assert_eq!(j.0[3], c(3., 0.));

        // calib_error > 0: a big element (2 -> ~1.x) shrinks toward alpha < 1
        let mut j = Mat2([c(2., 0.), c(0., 0.), c(0., 0.), c(3., 0.)]);
        norm_jones_impl(true, true, true, 0.1, wlm, &mut j, &uvw);
        let u2 = uvw[0] * uvw[0];
        let v2 = uvw[1] * uvw[1];
        let r2 = (u2 + v2) / (wlm * wlm);
        let alpha = (-2.0 * std::f64::consts::PI * 0.1 * 0.1 * r2).exp();
        // the kernel multiplies the element (here 2.0) by (1-alpha)/a + alpha
        let factor = (1.0 - alpha) / 2.0 + alpha;
        let want = 2.0 * factor;
        assert!(j.0[0].re < 2.0, "a strong element must shrink: {} vs 2", j.0[0]);
        assert!((j.0[0].re - want).abs() < 1e-12, "got {} want {}", j.0[0].re, want);
        assert!(alpha < 1.0, "with calib_error > 0 the floor is below 1");
    }

    /// `update_jones` with `estimate_weight = true` computes the SNR-dependent
    /// `weight_vary_jj` reweighting the kernel folds into the weights.
    ///
    /// Gains are **small** here on purpose: the C++ vetoes `weight_vary_jj -> 0`
    /// when the product of the gain moduli is > 2 (a "huge gain" heuristic), and
    /// `make_set`'s coordinate-encoding values are ~1000, which would trip it.
    #[test]
    fn weight_vary_jj_is_computed_from_adjacent_times() {
        // nt = 2, nd = 1, na = 2, nch = 1, values ~1.0, differing by 0.01 across
        // adjacent time slots so the adjacent-time differences are visible
        let (nt, nd, na, nch) = (2usize, 1usize, 2usize, 1usize);
        let mut v = Vec::with_capacity(nt * nd * na * nch * 4);
        for t in 0..nt {
            for a in 0..na {
                for _ in 0..4 {
                    let re = 1.0 + 0.01 * t as f32 + 0.02 * a as f32;
                    v.push(Complex32::new(re, 0.1));
                }
            }
        }
        let leaked: &'static [Complex32] =
            Box::leak(v.into_boxed_slice());
        let set = JonesSet {
            matrices: leaked,
            nt,
            nd,
            na,
            nch,
            time_map: None,
            chan_map: &[0],
            chan_frac: None,
            i_dir: 0,
        };

        let a0: &'static [i32] = Box::leak(vec![0, 1].into_boxed_slice());
        let a1: &'static [i32] = Box::leak(vec![1, 2].into_boxed_slice());
        let sum_j: &'static mut [f64] = Box::leak(vec![0.0f64; 4].into_boxed_slice());
        let sum_jc: &'static mut [f64] = Box::leak(vec![0.0f64; 8].into_boxed_slice());
        let params = JonesParams {
            kms: Some(set),
            beam: None,
            a0, a1,
            coefs: &[],
            mode_interpolation: 0,
            bda_jones_mode: 1,
            apply_amp: true,
            apply_phase: true,
            do_scale_jones: false,
            calib_error: 0.0,
            re_weight_snr: 1.0,
            alpha_reg: None,
            sum_jones: sum_j,
            sum_jones_chan: sum_jc,
            wave_length_mean: 0.21,
        };
        let mut js = JonesServer::new(params);
        js.reset_counter();
        js.update_jones(0, 0, &[0.0; 3], true, false).unwrap();
        // with unit-ish gains the estimate is a mild downweight, not a veto
        assert!(js.weight_vary_jj > 0.0 && js.weight_vary_jj <= 1.0,
                "weight vary factor must stay in (0, 1]: {}", js.weight_vary_jj);
        assert!(
            js.weight_vary_jj > 0.9,
            "small adjacent-time gains should barely downweight, got {}",
            js.weight_vary_jj
        );
        // and the sum can be consulted without a panic (sized 2 * n_grid_chan)
        assert_eq!(js.sum_jones().len(), 4);
        assert_eq!(js.sum_jones_chan().len(), 8);
    }


    // ---- beam linear frequency interpolation (meerkat_imaging#52) ----

    /// nt=1, nd=1, na=2, nch=3 beam: element p of (ant a, node k) = (1+a+p) * (k+1)^2 + i k.
    fn beam_cube() -> &'static [Complex32] {
        let mut v = Vec::new();
        for a in 0..2 {
            for k in 0..3 {
                for p in 0..4 {
                    v.push(Complex32::new(((1 + a + p) * (k + 1) * (k + 1)) as f32, k as f32));
                }
            }
        }
        Box::leak(v.into_boxed_slice())
    }

    /// Jones the server applies to baseline (0,1) at each visibility channel.
    fn serve(chan_map: &[i32], frac: Option<&[f32]>) -> Vec<(Mat2, Mat2)> {
        let cm: &'static [i32] = Box::leak(chan_map.to_vec().into_boxed_slice());
        let fr: Option<&'static [f32]> = frac.map(|f| &*Box::leak(f.to_vec().into_boxed_slice()));
        let set = JonesSet {
            matrices: beam_cube(),
            nt: 1,
            nd: 1,
            na: 2,
            nch: 3,
            time_map: None,
            chan_map: cm,
            chan_frac: fr,
            i_dir: 0,
        };
        let a0: &'static [i32] = Box::leak(vec![0].into_boxed_slice());
        let a1: &'static [i32] = Box::leak(vec![1].into_boxed_slice());
        let params = JonesParams {
            kms: None,
            beam: Some(set),
            a0,
            a1,
            coefs: &[],
            mode_interpolation: 0,
            bda_jones_mode: 1,
            apply_amp: true,
            apply_phase: true,
            do_scale_jones: false,
            calib_error: 0.0,
            re_weight_snr: 0.0,
            alpha_reg: None,
            sum_jones: Box::leak(vec![0.0f64; 4].into_boxed_slice()),
            sum_jones_chan: Box::leak(vec![0.0f64; 8].into_boxed_slice()),
            wave_length_mean: 0.21,
        };
        let mut js = JonesServer::new(params);
        js.reset_counter();
        (0..chan_map.len())
            .map(|c| {
                js.update_jones(0, c, &[0.0; 3], false, false).unwrap();
                (js.j0, js.j1)
            })
            .collect()
    }

    #[test]
    fn beam_interp_exact_at_nodes_equals_nearest() {
        let nearest = serve(&[0, 1, 2], None);
        let lin = serve(&[0, 1, 2], Some(&[0.0, 0.0, 0.0]));
        assert_eq!(nearest, lin);
        // frac 0 at the upper end of a pair is the same as the lower node of the next
        let lin2 = serve(&[0, 0, 1], Some(&[0.0, 1.0, 1.0]));
        assert_eq!(lin2[1], nearest[1]);
        assert_eq!(lin2[2], nearest[2]);
    }

    #[test]
    fn beam_interp_midpoint_is_the_average_and_extrapolates() {
        let n = serve(&[0, 1, 2], None);
        let r = serve(&[0, 1, 0, 1, 1], Some(&[0.5, 0.5, -0.5, 1.5, 0.25]));
        for k in 0..4 {
            assert_eq!(r[0].0 .0[k], (n[0].0 .0[k] + n[1].0 .0[k]) * 0.5);
            assert_eq!(r[1].1 .0[k], (n[1].1 .0[k] + n[2].1 .0[k]) * 0.5);
            // below node 0: J0 - 0.5 (J1 - J0)
            let e = n[0].0 .0[k] * 1.5 - n[1].0 .0[k] * 0.5;
            assert!((r[2].0 .0[k] - e).abs() < 1e-12);
            // above node 2 (pair 1,2 at frac 1.5)
            let e = n[1].1 .0[k] * -0.5 + n[2].1 .0[k] * 1.5;
            assert!((r[3].1 .0[k] - e).abs() < 1e-12);
            let e = n[1].0 .0[k] * 0.75 + n[2].0 .0[k] * 0.25;
            assert!((r[4].0 .0[k] - e).abs() < 1e-12);
        }
    }

    #[test]
    fn beam_interp_cache_is_per_visibility_channel() {
        // two channels sharing a node but with different fracs must not share a Jones
        let r = serve(&[0, 0], Some(&[0.25, 0.75]));
        assert_ne!(r[0].0, r[1].0);
    }

    #[test]
    fn validate_chan_frac_rejects_bad_input() {
        assert!(validate_chan_frac(&[0, 1], &[0.0, 0.5], 3).is_ok());
        assert!(validate_chan_frac(&[0, 2], &[0.0, 0.0], 3).is_ok());
        // upper node out of range only matters when frac != 0
        assert!(validate_chan_frac(&[0, 2], &[0.0, 0.5], 3).is_err());
        assert!(validate_chan_frac(&[0, 1], &[0.0], 3).is_err());
        assert!(validate_chan_frac(&[0, 3], &[0.0, 0.0], 3).is_err());
        assert!(validate_chan_frac(&[0, -1], &[0.0, 0.0], 3).is_err());
        assert!(validate_chan_frac(&[0], &[f32::NAN], 3).is_err());
    }
}
