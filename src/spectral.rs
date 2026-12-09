//! The SSD2 spectral model array, built in Rust instead of numpy (#29, S4/S5 prerequisite).
//!
//! `ClassParamMachine.GiveModelArray` turns one GA individual (a flat `float32` parameter
//! vector) into the `(NFreqBands, NPixListParms)` model plane the convolution consumes.  It
//! was measured as **48.9% of the per-individual SSD2 fitness work** and it is the *GIL-bound*
//! half of it (`Tests/GridderHarness/ssd2_gil_pricing.py`): the convolution releases the GIL,
//! this did not.  That is why the thread ceiling for the per-individual work is only ~1.9x
//! against the process pool's ~3.2x, and therefore why `WorkerFitness` cannot be removed yet.
//!
//! Porting it moves the GIL-bound half into a call that holds the GIL for none of its work, so
//! a thread pool can spread it.  Two properties matter as much as the speed:
//!
//! # Numerics
//!
//! The Python it replaces computes, per pixel, with `BeamEnable=True` (the SSD2 default,
//! `ClassParamMachine.py:105`):
//!
//! ```text
//! S[pix, f]  = exp( sum_{k>=1} a[pix, k] * (ln(f / RefFreq))^k )
//! flux[pix]  = sqrt( sum_f BeamFactor[f] * S[pix, f]^2 ) / sqrt( sum_f BeamWeightSq[f] )
//! flux[pix] /= sqrt(MeanJonesBand)
//! flux[pix] *= a[pix, 0]
//! ```
//!
//! and stores it into a `float32` plane.  This port keeps that order exactly and does the
//! arithmetic in `f64`, as numpy does.  Three things are deliberately *precomputed in Python*
//! so the Rust does not have to reproduce them bit-for-bit:
//!
//! * `BeamFactor` / `BeamFactorWeightSq` come from `GiveBeamFactorsFacet`, and the weight is
//!   passed already summed (`np.sum(BeamFactorWeightSq)`) -- small vectors, computed once per
//!   island;
//! * the per-band frequency list `freqs[iChannel]`, which may differ in length per band.
//!
//! What remains is `ln`, `exp`, `powf` and the summation orders.  numpy uses SIMD kernels for
//! `log`/`exp` and pairwise summation for `sum`, so the `f64` intermediates can differ from this
//! scalar port by a few ULP; the result is **cast to `float32`**, where that is far below one
//! ULP.  The differential test therefore pins the `f32` output, not the `f64` intermediate --
//! and the SSD2 leg's own run-to-run spread is ~0.5% (`DDFacet#29`), orders of magnitude larger.
//!
//! Powers follow numpy's `npy_pow` special cases (`k=0 -> 1`, `k=1 -> x`, `k=2 -> x*x`) because
//! numpy takes those branches and `powf(x, 2.0)` is not required to be the same rounding.
//!
//! # Memory
//!
//! The Python path allocates a `(NPix, NFreq)` `f64` temporary per band for the spectral sum
//! (and again for its square and the product).  Here the whole per-pixel spectral sum lives in
//! registers and the result is written straight into the caller's `f32` plane: the only heap
//! this allocates is the `nf * norder` power table for the current band (a few hundred bytes),
//! allocated once and reused across bands.  Nothing is allocated per pixel and nothing per band
//! after the first.
//!
//! # Safety
//!
//! Safe Rust throughout -- no `unsafe`, and no raw pointers: the inputs and the output are
//! borrowed slices whose lengths are validated up front, so every index in the inner loop is
//! bounds-checked by the compiler.  The `'a` lifetime on [`ModelArrayPlan`] is what makes that
//! possible: the plan cannot outlive the numpy buffers it borrows, so the function cannot be
//! handed a dangling view.
//!
//! The work is deliberately **single-threaded**: it is small per call (microseconds) and every
//! caller is already inside a fan-out (the fitness workers, or the rayon pools).  Spawning here
//! would add rayon overhead to a microsecond kernel and, worse, oversubscribe the machine the
//! way the OpenMP calls this crate replaced used to.
//!
//! **The GIL must be released by hand.**  PyO3 does *not* drop the GIL for a `#[pyfunction]`
//! merely because its arguments are typed numpy views -- the whole body runs with the GIL held
//! unless it says otherwise.  This port was written on the opposite assumption and the harness
//! caught it: `GiveModelArray` scaled only **1.10x on 4 threads** against `Convolve`'s 1.92x,
//! which is the signature of a function that never lets go (numpy's own ops release the GIL
//! internally, so the numpy path it replaced scaled *better* than the Rust one).  The fix is
//! this crate's established "parse under the GIL, work outside it" split (`lib.rs:592`,
//! `batch.rs:199`): extract and validate the slices while the GIL is held, then run the kernel
//! inside `py.detach(...)`.  The borrow guards for the numpy buffers stay alive across the
//! detach, and because they are `PyReadonlyArray` / `PyReadwriteArray` the buffers cannot be
//! freed or taken writable by another thread while the kernel runs.



/// Everything `build_poly_model_array` needs, borrowed from the caller's numpy buffers.
///
/// Borrowing (rather than owning) is what keeps the port allocation-free per pixel, and the
/// `'a` lifetime ties every slice to the numpy arrays so a caller cannot free one early.
pub struct ModelArrayPlan<'a> {
    /// The GA individual: `nparam * npix` `f32`, row-major as `(nparam, npix)`.
    pub v: &'a [f32],
    /// For each polynomial order, the row of `(nparam, npix)` holding it -- `Poly0` first.
    pub poly_slices: &'a [i32],
    pub nparam: usize,
    pub npix: usize,
    /// Per-band frequency lists, concatenated (`freq_offsets` delimits them).
    pub freqs: &'a [f64],
    /// `nbands + 1` offsets into `freqs` (and `beam`).
    pub freq_offsets: &'a [i32],
    pub ref_freq: f64,
    /// `BeamFactor` per band, concatenated like `freqs`.
    pub beam: &'a [f64],
    /// `sum(BeamFactorWeightSq)` per band -- summed in Python so no summation order is at stake.
    pub beam_weight_sq_sum: &'a [f64],
    /// `MeanJonesBand[band]`.
    pub mean_jones_band: &'a [f64],
}

/// The power table `ln(f/RefFreq)^k` for one band, reused across bands.
///
/// Kept in one `Vec` that is never reallocated after the first band, so a call allocates at
/// most once regardless of band count.
pub struct PowerTable {
    data: Vec<f64>,
    norder: usize,
    nf: usize,
}

impl PowerTable {
    pub fn new(capacity: usize, norder: usize) -> Self {
        PowerTable { data: vec![0.0; capacity * norder], norder, nf: 0 }
    }

    /// Fill for this band's frequencies, matching numpy's `npy_pow` special cases.
    pub fn fill(&mut self, freqs: &[f64], ref_freq: f64) {
        self.nf = freqs.len();
        for (fi, &f) in freqs.iter().enumerate() {
            let x = (f / ref_freq).ln();
            let base = fi * self.norder;
            self.data[base] = 1.0;
            if self.norder > 1 {
                self.data[base + 1] = x;
            }
            if self.norder > 2 {
                self.data[base + 2] = x * x;
            }
            for k in 3..self.norder {
                self.data[base + k] = x.powf(k as f64);
            }
        }
    }

    #[inline]
    pub fn row(&self, fi: usize) -> &[f64] {
        &self.data[fi * self.norder..(fi + 1) * self.norder]
    }
}

/// Build the model plane into `out`, which is `nbands * npix` `f32` in C order.
///
/// Pure safe Rust with no Python types, so the unit tests below exercise *this* function rather
/// than a copy of its loops.  Errors are `String`s that the `#[pyfunction]` wrapper turns into
/// `ValueError`s naming the offending argument.
pub fn build_poly_model_array(plan: &ModelArrayPlan, out: &mut [f32]) -> Result<(), String> {
    let norder = plan.poly_slices.len();
    if norder == 0 {
        return Err("poly_slices is empty: there is no Poly0 to take the flux from".to_string());
    }
    if plan.nparam == 0 || plan.npix == 0 {
        return Err(format!(
            "nparam and npix must be positive, got nparam={} npix={}",
            plan.nparam, plan.npix
        ));
    }
    let expected_v = plan
        .nparam
        .checked_mul(plan.npix)
        .ok_or_else(|| "nparam * npix overflows usize".to_string())?;
    if plan.v.len() != expected_v {
        return Err(format!(
            "v has {} elements but nparam * npix = {} * {} = {}",
            plan.v.len(),
            plan.nparam,
            plan.npix,
            expected_v
        ));
    }
    for (k, &s) in plan.poly_slices.iter().enumerate() {
        if s < 0 || s as usize >= plan.nparam {
            return Err(format!(
                "poly_slices[{}] = {} is not a row of the (nparam={}, npix) parameter array",
                k, s, plan.nparam
            ));
        }
    }
    if plan.freq_offsets.len() < 2 {
        return Err("freq_offsets needs one entry per band plus a terminator".to_string());
    }
    let nbands = plan.freq_offsets.len() - 1;
    if out.len() != nbands * plan.npix {
        return Err(format!(
            "out has {} elements but nbands * npix = {} * {} = {}",
            out.len(),
            nbands,
            plan.npix,
            nbands * plan.npix
        ));
    }
    if plan.beam.len() != plan.freqs.len() {
        return Err(format!(
            "beam has {} elements but freqs has {}: they are concatenated per band and must match",
            plan.beam.len(),
            plan.freqs.len()
        ));
    }
    if plan.beam_weight_sq_sum.len() != nbands || plan.mean_jones_band.len() != nbands {
        return Err(format!(
            "beam_weight_sq_sum / mean_jones_band must have one entry per band ({}), got {} / {}",
            nbands,
            plan.beam_weight_sq_sum.len(),
            plan.mean_jones_band.len()
        ));
    }

    // One allocation for the whole call: the largest band's power table.
    let mut max_nf = 0usize;
    for band in 0..nbands {
        let (f0, f1) = band_range(plan.freq_offsets, band, plan.freqs.len(), nbands)?;
        max_nf = max_nf.max(f1 - f0);
    }
    let mut powers = PowerTable::new(max_nf, norder);

    for band in 0..nbands {
        let (f0, f1) = band_range(plan.freq_offsets, band, plan.freqs.len(), nbands)?;
        let nf = f1 - f0;
        powers.fill(&plan.freqs[f0..f1], plan.ref_freq);

        let inv_weight = plan.beam_weight_sq_sum[band].sqrt();
        let inv_jones = plan.mean_jones_band[band].sqrt();
        let out_band = &mut out[band * plan.npix..(band + 1) * plan.npix];

        for (pix, out_pix) in out_band.iter_mut().enumerate() {
            // The spectral sum, entirely in registers -- no (NPix, NFreq) temporary.
            let mut acc = 0.0f64;
            for fi in 0..nf {
                let row = powers.row(fi);
                let mut spec = 0.0f64;
                // k = 0 contributes nothing: `a[:, 0] = 0.`
                for (&ps, &rk) in plan.poly_slices[1..norder].iter().zip(row.iter().skip(1)) {
                    let a = plan.v[ps as usize * plan.npix + pix] as f64;
                    spec += a * rk;
                }
                let s = spec.exp();
                acc += plan.beam[f0 + fi] * s * s;
            }
            // Same order as the Python: sqrt, then each division, then the flux multiply.
            let mut flux = acc.sqrt();
            flux /= inv_weight;
            flux /= inv_jones;
            let s0 = plan.v[plan.poly_slices[0] as usize * plan.npix + pix] as f64;
            flux *= s0;
            *out_pix = flux as f32;
        }
    }
    Ok(())
}

/// The `[f0, f1)` slice of `freqs` belonging to `band`, validated.
pub fn band_range(
    offsets: &[i32],
    band: usize,
    freqs_len: usize,
    nbands: usize,
) -> Result<(usize, usize), String> {
    let f0 = offsets[band];
    let f1 = offsets[band + 1];
    if f0 < 0 || f1 < f0 {
        return Err(format!(
            "freq_offsets is not monotone at band {}: [{}, {}]",
            band, f0, f1
        ));
    }
    let (f0, f1) = (f0 as usize, f1 as usize);
    if f1 > freqs_len {
        return Err(format!(
            "freq_offsets[{}] = {} runs past the end of freqs ({} elements) -- band {} of {}",
            band + 1,
            f1,
            freqs_len,
            band,
            nbands
        ));
    }
    Ok((f0, f1))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plan over a small, hand-checkable case: 2 bands, 3 orders, 3 pixels.
    pub fn plan<'a>(
        v: &'a [f32],
        slices: &'a [i32],
        freqs: &'a [f64],
        offsets: &'a [i32],
        beam: &'a [f64],
        weights: &'a [f64],
        jones: &'a [f64],
    ) -> ModelArrayPlan<'a> {
        ModelArrayPlan {
            v,
            poly_slices: slices,
            nparam: 3,
            npix: 3,
            freqs,
            freq_offsets: offsets,
            ref_freq: 1.0,
            beam,
            beam_weight_sq_sum: weights,
            mean_jones_band: jones,
        }
    }

    /// The whole point: with a flat spectrum (every `Poly k>0` zero) the flux is
    /// `Poly0 * sqrt(nf) / sqrt(sum(weights)) / sqrt(jones)`, because every `S` is `exp(0) = 1`.
    #[test]
    fn flat_spectrum_matches_the_closed_form() {
        let v = [1.0f32, 2.0, 4.0, /* Poly0 */ 0.0, 0.0, 0.0, /* Poly1 */ 0.0, 0.0, 0.0];
        let slices = [0, 1, 2];
        let freqs = [1.0f64, 2.0];
        let offsets = [0, 2, 2]; // band 0 has two channels, band 1 none
        let beam = [3.0f64, 3.0];
        let weights = [1.0f64, 1.0];
        let jones = [1.0f64, 1.0];
        let p = plan(&v, &slices, &freqs, &offsets, &beam, &weights, &jones);

        let mut out = vec![0.0f32; 2 * 3];
        build_poly_model_array(&p, &mut out).expect("build must succeed");

        // band 0: sqrt(3*1 + 3*1) / sqrt(1) / sqrt(1) = sqrt(6)
        let expect = 6.0f64.sqrt();
        for pix in 0..3 {
            let s0 = v[pix] as f64;
            assert!(
                (out[pix] as f64 - expect * s0).abs() <= 1e-6 * expect * s0.abs().max(1.0),
                "band 0 pixel {}: got {} want {}",
                pix,
                out[pix],
                expect * s0
            );
        }
        // band 1 has no channels: the sum is 0, so the flux is 0
        for pix in 0..3 {
            assert_eq!(out[3 + pix], 0.0, "band 1 must be zero when it has no channels");
        }
    }

    /// `a[:, 0]` is the flux and must not feed the spectral sum, and the higher orders must
    /// actually change the answer -- otherwise the test above would pass on a broken port.
    #[test]
    fn higher_orders_move_the_spectrum() {
        let freqs = [1.0f64, 2.0, 4.0];
        let offsets = [0, 3, 3];
        let beam = [1.0f64, 1.0, 1.0];
        let weights = [1.0f64, 0.0];
        let jones = [1.0f64, 1.0];
        let slices = [0, 1, 2];

        // 3 parameter rows (Poly0, Poly1, Poly2) x 3 pixels = 9 values.
        let flat = [1.0f32, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let sloped = [1.0f32, 1.0, 1.0, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0];

        let mut a = vec![0.0f32; 2 * 3]; // nbands * npix
        let mut b = vec![0.0f32; 2 * 3];
        build_poly_model_array(&plan(&flat, &slices, &freqs, &offsets, &beam, &weights, &jones), &mut a)
            .unwrap();
        build_poly_model_array(&plan(&sloped, &slices, &freqs, &offsets, &beam, &weights, &jones), &mut b)
            .unwrap();

        assert!(a[0] > 0.0);
        assert!(
            (a[0] - b[0]).abs() > 1e-6,
            "Poly1 must change the spectrum: flat {} vs sloped {}",
            a[0],
            b[0]
        );
    }

    /// Malformed shapes are refused by name rather than read out of bounds -- the reason the
    /// lengths are validated before any indexing happens.
    #[test]
    fn malformed_input_is_rejected_by_name() {
        let v = [1.0f32; 3]; // needs 9
        let slices = [0, 1, 2];
        let freqs = [1.0f64];
        let offsets = [0, 1];
        let beam = [1.0f64];
        let weights = [1.0f64];
        let jones = [1.0f64];
        let p = plan(&v, &slices, &freqs, &offsets, &beam, &weights, &jones);
        let mut out = vec![0.0f32; 3];
        let err = build_poly_model_array(&p, &mut out).unwrap_err();
        assert!(err.contains("v has 3 elements"), "unhelpful error: {}", err);
    }

    /// A `Poly` slice that is not a row of the parameter array is refused, and a negative one
    /// with it -- a Python `iSlice` of `-1` would otherwise wrap to the last row.
    #[test]
    fn out_of_range_poly_slice_is_rejected() {
        let v = [0.0f32; 9];
        let freqs = [1.0f64];
        let offsets = [0, 1];
        let beam = [1.0f64];
        let weights = [1.0f64];
        let jones = [1.0f64];
        let mut out = vec![0.0f32; 3];

        for bad in [-1i32, 3] {
            let slices = [0, bad];
            let p = plan(&v, &slices, &freqs, &offsets, &beam, &weights, &jones);
            let err = build_poly_model_array(&p, &mut out).unwrap_err();
            assert!(err.contains("poly_slices[1]"), "unhelpful error: {}", err);
        }
    }
}
