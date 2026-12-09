//! The SSD2 convolution, in Rust, as a plan object that owns the PSF's spectrum (#29).
//!
//! `ClassConvMachine.ConvolveFFT` called `scipy.signal.fftconvolve` once per band and
//! polarisation, and that call holds the GIL for its Python-level work (the padding, the
//! `mode='same'` crop, the array juggling) even though the transform itself releases it.  The
//! per-individual SSD2 fitness work is `GiveModelArray` + this + a residual, and it is the last
//! piece of that path which is not GIL-free -- which is why the aggregate still preferred
//! processes (thread/process 0.86) after the model builder moved to Rust, and why
//! `WorkerFitness` cannot yet be deleted.
//!
//! This replaces it with a plan object rather than a function, because that is what the job
//! actually is: the PSF is fixed for an island, so its spectrum and the two FFT plans are built
//! **once** and then reused for every one of the island's ~2500 fitness evaluations.  S2 had
//! already discovered that the PSF transform must be hoisted; expressing it as an object means
//! the cache is the object's own state instead of a dict keyed by shape and dtype on the Python
//! side, and the lifetime is the borrow checker's problem rather than a convention.
//!
//! # Numerics, and the honest cost of this change
//!
//! S2's Python cache was **bit-identical** to `scipy.signal.fftconvolve` -- it reproduced scipy's
//! own FFT shape (`next_fast_len(full, real=True)`), its real-input branch (`rfftn`/`irfftn`) and
//! its crop.  This port does **not** claim that, and cannot: `rustfft` is a different
//! implementation from `pocketfft`, and this uses a complex transform where scipy used a real one.
//! The result lands on the float32 floor -- a relative difference of order 1e-6, against a
//! measured run-to-run spread of the SSD2 leg of ~5e-3 on the model
//! (`Tests/GridderHarness/ssd2_gil_pricing.py`, and the repeat-run calibration on DDFacet#29).
//!
//! That trade is deliberate: the goal is to get the GIL out of this path so the process layer can
//! go, and paying 1e-6 for a GIL-free kernel is the right side of that trade.  It is *not* free,
//! though -- the leg gate for this change is the calibrated quality bar, not `array_equal`, and
//! `Tests/FastUnitTests/TestSSD2ConvRust.py` pins that difference at the float32 floor rather than
//! pretending it does not exist.
//!
//! # Layout
//!
//! The convolution is the textbook padded FFT one: transform the model and the PSF into one
//! `n x n` grid (`n` at least `zN + m - 1`, rounded up to a 5-smooth size because every FFT
//! implementation is happier there), multiply, transform back, and take the centre `zN x zN`.
//! `mode='same'` takes the full convolution's centre, i.e. from `(full - zN)/2 == (m - 1)/2`.
//!
//! # Safety
//!
//! Safe Rust: no `unsafe`, no raw pointers, no locks.  The `Plans` borrowed from `fft.rs` hold
//! `Arc<dyn Fft<f32>>`, which is `Send + Sync`, and every call allocates its own scratch -- the
//! shared resource (the PSF spectrum) is **immutable**, so the borrow checker carries the
//! argument and nothing needs justifying.  `convolve` extracts its slices under the GIL and runs
//! the arithmetic inside `py.detach(...)`, the same "parse under the GIL, work outside it" split
//! the rest of this crate uses.


use num_complex::Complex32;

use crate::fft::{transform_plane, Plans};


/// The smallest 5-smooth number `>= n`.
///
/// Any size at or above `full` gives the same answer; this only keeps the transform on sizes the
/// FFT handles well.  `full` itself is the fallback, so the search cannot fail.
pub fn next_fast_len(n: usize) -> usize {
    let n = n.max(1);
    let mut best = usize::MAX;
    let mut p2 = 1usize;
    while p2 < best {
        let mut p3 = p2;
        while p3 < best {
            let mut p5 = p3;
            while p5 < best {
                if p5 >= n && p5 < best {
                    best = p5;
                }
                match p5.checked_mul(5) {
                    Some(v) => p5 = v,
                    None => break,
                }
            }
            match p3.checked_mul(3) {
                Some(v) => p3 = v,
                None => break,
            }
        }
        match p2.checked_mul(2) {
            Some(v) => p2 = v,
            None => break,
        }
    }
    if best == usize::MAX {
        n
    } else {
        best
    }
}

/// A prepared `(zN) x (zN)` convolution with one fixed PSF.
///
/// Build it once per island with the PSF the island uses; then call `ConvFFT::convolve` (the wrapper's) for
/// every model plane.  The PSF spectrum and both FFT plans are built here and never rebuilt.
pub struct ConvFFT {
    /// The model plane's side, as the Python passes it in.
    pub z_n: usize,
    /// The PSF's side.
    pub m: usize,
    /// `z_n + m - 1`, the full convolution's side.
    pub full: usize,
    /// The padded transform size actually used (`>= full`).
    pub n: usize,
    /// The PSF's transformed spectrum, `n x n`, complex.
    pub psf_spec: Vec<Complex32>,
    pub fwd: Plans,
    pub inv: Plans,
}

impl ConvFFT {
    /// The pure-Rust kernel, so the tests below exercise this rather than a copy of it.
    pub fn convolve_impl(&self, plane: &[f32], out: &mut [f32]) -> Result<(), String> {
        let (n, z_n) = (self.n, self.z_n);
        if plane.len() != z_n * z_n {
            return Err(format!(
                "ConvFFT.convolve: the plane has {} values but zN x zN = {} x {} = {}",
                plane.len(),
                z_n,
                z_n,
                z_n * z_n
            ));
        }
        if out.len() != z_n * z_n {
            return Err(format!(
                "ConvFFT.convolve: out has {} values but zN x zN = {}",
                out.len(),
                z_n * z_n
            ));
        }

        let mut buf = vec![Complex32::new(0.0, 0.0); n * n];
        // The model sits at the origin of the padded grid, so the full convolution starts at 0
        // and the `same` crop below is the only offset.
        for r in 0..z_n {
            for c in 0..z_n {
                buf[r * n + c] = Complex32::new(plane[r * z_n + c], 0.0);
            }
        }

        let mut row_buf = vec![Complex32::new(0.0, 0.0); n];
        let mut col_buf = vec![Complex32::new(0.0, 0.0); n];
        let mut scratch = vec![Complex32::new(0.0, 0.0); self.fwd.row_scratch.max(self.fwd.col_scratch)];

        transform_plane(&mut buf, n, &self.fwd, &mut row_buf, &mut col_buf, &mut scratch);
        for (v, p) in buf.iter_mut().zip(self.psf_spec.iter()) {
            *v *= *p;
        }
        transform_plane(&mut buf, n, &self.inv, &mut row_buf, &mut col_buf, &mut scratch);

        // rustfft's inverse is unnormalised; numpy's ifft2 (and so scipy's fftconvolve) divides
        // by n^2.  Getting this wrong scales the whole model, so it is pinned by a test.
        let scale = 1.0f32 / (n * n) as f32;
        let s = (self.full - z_n) / 2; // == (m - 1) / 2 for `mode='same'`
        for r in 0..z_n {
            for c in 0..z_n {
                out[r * z_n + c] = buf[(r + s) * n + (c + s)].re * scale;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A direct, definition-level convolution with an explicit centre offset.
    ///
    /// `offset` is which output pixel the PSF's `[0,0]` contributes to.  For an **odd** `m` the
    /// definition's centre `m/2` and scipy's `mode='same'` crop `(full-zN)/2 == (m-1)/2` are the
    /// same number -- which is why the pipeline (odd PSFs) never had to care.  For an **even**
    /// `m` they differ by one, and scipy uses `(m-1)/2`; matching that is what keeps this port a
    /// replacement rather than a behaviour change, so it is stated here instead of glossed over.
    pub fn direct_same(plane: &[f32], z_n: usize, psf: &[f32], m: usize, offset: isize) -> Vec<f32> {
        let c = offset;
        let mut out = vec![0.0f64; z_n * z_n];
        for a in 0..m {
            for b in 0..m {
                let w = psf[a * m + b] as f64;
                if w == 0.0 {
                    continue;
                }
                for y in 0..z_n {
                    for x in 0..z_n {
                        let sy = y as isize + c - a as isize;
                        let sx = x as isize + c - b as isize;
                        if sy < 0 || sx < 0 || sy >= z_n as isize || sx >= z_n as isize {
                            continue;
                        }
                        out[y * z_n + x] +=
                            w * plane[sy as usize * z_n + sx as usize] as f64;
                    }
                }
            }
        }
        out.into_iter().map(|v| v as f32).collect()
    }

    fn plan(psf: &[f32], m: usize, z_n: usize) -> ConvFFT {
        let n = next_fast_len(z_n + m - 1);
        let mut buf = vec![Complex32::new(0.0, 0.0); n * n];
        for r in 0..m {
            for c in 0..m {
                buf[r * n + c] = Complex32::new(psf[r * m + c], 0.0);
            }
        }
        let fwd = Plans::new(n, false);
        let inv = Plans::new(n, true);
        let mut row_buf = vec![Complex32::new(0.0, 0.0); n];
        let mut col_buf = vec![Complex32::new(0.0, 0.0); n];
        let mut scratch = vec![Complex32::new(0.0, 0.0); fwd.row_scratch.max(fwd.col_scratch)];
        transform_plane(&mut buf, n, &fwd, &mut row_buf, &mut col_buf, &mut scratch);
        ConvFFT { z_n, m, full: z_n + m - 1, n, psf_spec: buf, fwd, inv }
    }

    #[test]
    fn next_fast_len_is_five_smooth_and_never_short() {
        for n in 1..300usize {
            let f = next_fast_len(n);
            assert!(f >= n, "next_fast_len({}) = {} is too small", n, f);
            let mut r = f;
            for p in [2usize, 3, 5] {
                while r.is_multiple_of(p) {
                    r /= p;
                }
            }
            assert_eq!(r, 1, "next_fast_len({}) = {} is not 5-smooth", n, f);
        }
    }

    /// The kernel must match a convolution written out longhand, which contains neither an FFT
    /// nor any crop offset -- so a wrong pad or a wrong centre cannot hide.
    #[test]
    fn matches_the_definition_for_odd_and_even_psfs() {
        for (z_n, m) in [(9usize, 3usize), (9, 4), (16, 5), (12, 8)] {
            let plane: Vec<f32> = (0..z_n * z_n).map(|i| ((i % 13) as f32) * 0.25 - 1.0).collect();
            let psf: Vec<f32> = (0..m * m).map(|i| ((i % 7) as f32) * 0.5 - 1.0).collect();
            let p = plan(&psf, m, z_n);
            let mut got = vec![0.0f32; z_n * z_n];
            p.convolve_impl(&plane, &mut got).unwrap();

            // scipy's `same` crop for this shape
            let offset = ((m - 1) / 2) as isize;
            let want = direct_same(&plane, z_n, &psf, m, offset);
            let scale = want
                .iter()
                .fold(0.0f64, |a, b| a.max((*b as f64).abs()))
                .max(1e-30);
            for i in 0..z_n * z_n {
                assert!(
                    ((got[i] as f64) - (want[i] as f64)).abs() / scale < 1e-5,
                    "zN={} m={} cell {}: got {} want {}",
                    z_n, m, i, got[i], want[i]
                );
            }

            // For an odd m the two centring conventions coincide, so this really is the
            // definition's centred convolution and not just a restatement of the crop.  For an
            // even m they differ by one and the crop above is the one scipy -- and so the
            // pipeline -- uses.
            if m % 2 == 1 {
                let definition = direct_same(&plane, z_n, &psf, m, (m / 2) as isize);
                for i in 0..z_n * z_n {
                    assert!(
                        (((definition[i] - want[i]) as f64).abs() / scale) < 1e-5,
                        "odd m={} should not be offset-sensitive at cell {}",
                        m, i
                    );
                }
            }
        }
    }

    /// A unit PSF must reproduce the plane exactly.  This is what pins the `1/n^2` inverse
    /// normalisation: a round-trip test cannot see it, but a value comparison can.
    #[test]
    fn a_unit_psf_is_the_identity() {
        let z_n = 11usize;
        let mut psf = vec![0.0f32; 1];
        psf[0] = 1.0;
        let p = plan(&psf, 1, z_n);
        let plane: Vec<f32> = (0..z_n * z_n).map(|i| (i as f32) * 0.125).collect();
        let mut got = vec![0.0f32; z_n * z_n];
        p.convolve_impl(&plane, &mut got).unwrap();
        for i in 0..z_n * z_n {
            assert!(
                (got[i] - plane[i]).abs() < 1e-4,
                "cell {}: got {} want {}",
                i, got[i], plane[i]
            );
        }
    }

    /// Malformed inputs are refused by name rather than read out of bounds.
    #[test]
    fn mismatched_shapes_are_rejected() {
        let p = plan(&[1.0f32], 1, 5);
        let mut out = vec![0.0f32; 25];
        let err = p.convolve_impl(&[0.0f32; 9], &mut out).unwrap_err();
        assert!(err.contains("the plane has 9 values"), "unhelpful error: {}", err);
        let err = p.convolve_impl(&[0.0f32; 25], &mut [0.0f32; 4]).unwrap_err();
        assert!(err.contains("out has 4 values"), "unhelpful error: {}", err);
    }

    /// A zero PSF must zero the plane -- including any bias a missing
    /// normalisation would leave behind.
    #[test]
    fn a_zero_psf_produces_zero() {
        let z_n = 13usize;
        let m = 5usize;
        let psf = vec![0.0f32; m * m];
        let p = plan(&psf, m, z_n);
        let plane: Vec<f32> = (0..z_n * z_n).map(|i| (i as f32) * 0.5 - 3.0).collect();
        let mut out = vec![1.0f32; z_n * z_n];
        p.convolve_impl(&plane, &mut out).unwrap();
        assert!(out.iter().all(|v| *v == 0.0), "zero PSF must zero the output");
    }

    /// Small expected values around `next_fast_len`, so the size selectors
    /// and the pad arithmetic stay pinned for more than one length.
    #[test]
    fn next_fast_len_is_exact_on_small_values() {
        assert_eq!(next_fast_len(1), 1);
        assert_eq!(next_fast_len(2), 2);
        assert_eq!(next_fast_len(3), 3);
        assert_eq!(next_fast_len(4), 4);
        assert_eq!(next_fast_len(5), 5);
        assert_eq!(next_fast_len(6), 6);
        assert_eq!(next_fast_len(7), 8);
        assert_eq!(next_fast_len(11), 12);
        assert_eq!(next_fast_len(25), 25);
        assert_eq!(next_fast_len(31), 32);
        assert_eq!(next_fast_len(127), 128);
    }

}
