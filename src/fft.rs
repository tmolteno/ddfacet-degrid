//! Batched 2-D FFTs on rayon threads, with the plan made once and *borrowed*.
//!
//! This replaces the pyfftw path for the batched/collapsed code path.  The design
//! point, in the owner's words: **"we don't need to serialize the fft plans as they
//! can be borrowed between rayon threads."**
//!
//! `rustfft`'s planner hands back an `Arc<dyn Fft<f32>>`, and `Fft` is `Send + Sync`,
//! so a plan is made **once per shape** and borrowed by every rayon task that needs
//! it.  Each task gets its own scratch buffer from `map_init`, so there is no shared
//! mutable state anywhere in the region -- and therefore **no `unsafe` and no locking
//! protocol**.
//!
//! That is worth stating as a contrast, because it is the opposite of the shared
//! `vis` buffer in `degrid.rs`: there, an aliasing `&mut` had to be made sound by the
//! per-row semaphore protocol and the argument written down in a safety comment;
//! here the shared resource is *immutable*, so the borrow checker carries the
//! argument and nothing needs justifying.  Where a resource can be made immutable
//! with per-task scratch, that is the shape to reach for.
//!
//! ## Layout and normalisation
//!
//! `data` is a stack of `n_planes` square planes of `n x n` complex values, row-major,
//! and every plane is transformed independently --- which is how the facet machine
//! uses its FFT machine (a stack of channel/polarisation planes per facet).
//!
//! The forward transform matches `numpy.fft.fft2` (no scaling), and the inverse
//! matches `numpy.fft.ifft2`, i.e. **scaled by `1/(n*n)`**.  Getting that scaling
//! wrong would be invisible in a round-trip test (it would cancel) and wrong in the
//! pipeline, so it is pinned by a delta/constant test below rather than only by
//! round-tripping.

use num_complex::Complex32;
use rayon::prelude::*;
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

/// A pair of plans for one square plane size, made once per call and borrowed.
pub struct Plans {
    pub row: Arc<dyn Fft<f32>>,
    pub col: Arc<dyn Fft<f32>>,
    pub row_scratch: usize,
    pub col_scratch: usize,
}

impl Plans {
    pub fn new(n: usize, inverse: bool) -> Plans {
        let mut planner = FftPlanner::<f32>::new();
        let (row, col) = if inverse {
            (planner.plan_fft_inverse(n), planner.plan_fft_inverse(n))
        } else {
            (planner.plan_fft_forward(n), planner.plan_fft_forward(n))
        };
        Plans {
            row_scratch: row.get_inplace_scratch_len(),
            col_scratch: col.get_inplace_scratch_len(),
            row,
            col,
        }
    }
}

/// One plane, transformed along rows then along columns.
///
/// The column pass copies each column into a contiguous buffer and back, because
/// `rustfft` transforms contiguous slices only.  That is a copy more than a
/// transpose-based implementation would do, and it is deliberate for a first
/// version: the obvious implementation is the one that can be checked.
pub fn transform_plane(
    plane: &mut [Complex32],
    n: usize,
    plans: &Plans,
    row_buf: &mut [Complex32],
    col_buf: &mut [Complex32],
    scratch: &mut [Complex32],
) {
    debug_assert_eq!(plane.len(), n * n);
    for r in 0..n {
        let row = &mut plane[r * n..(r + 1) * n];
        row_buf.copy_from_slice(row);
        plans.row.process_with_scratch(row_buf, scratch);
        row.copy_from_slice(row_buf);
    }
    for c in 0..n {
        for r in 0..n {
            col_buf[r] = plane[r * n + c];
        }
        plans.col.process_with_scratch(col_buf, scratch);
        for r in 0..n {
            plane[r * n + c] = col_buf[r];
        }
    }
}

/// Check the stack's geometry; shared by the parallel and serial entries.
fn check_stack(data_len: usize, n_planes: usize, n: usize) -> Result<(), String> {
    if n == 0 {
        return Err("fft2_batch: plane side is zero".to_string());
    }
    if data_len != n_planes * n * n {
        return Err(format!(
            "fft2_batch: data length {} does not match {} planes of {}x{}",
            data_len, n_planes, n, n
        ));
    }
    Ok(())
}

/// The per-task buffers: allocated once per rayon task (or once per serial call) rather
/// than once per plane.
fn make_buffers(n: usize, plans: &Plans) -> (Vec<Complex32>, Vec<Complex32>, Vec<Complex32>) {
    (
        vec![Complex32::default(); n],
        vec![Complex32::default(); n],
        vec![Complex32::default(); plans.row_scratch.max(plans.col_scratch)],
    )
}

/// One plane, transformed and (for the inverse) normalised.  Both entries run exactly
/// this per plane, which is why their outputs are bit-identical.
fn one_plane(
    plane: &mut [Complex32],
    n: usize,
    inverse: bool,
    scale: f32,
    plans: &Plans,
    bufs: &mut (Vec<Complex32>, Vec<Complex32>, Vec<Complex32>),
) {
    let (row_buf, col_buf, scratch) = bufs;
    transform_plane(plane, n, plans, row_buf, col_buf, scratch);
    if inverse {
        // numpy's ifft2 normalises by 1/N; rustfft's inverse does not.
        for v in plane.iter_mut() {
            *v *= scale;
        }
    }
}

/// Transform every plane of the stack, in parallel, with one plan per shape.  The
/// planes are spread over whichever rayon pool the caller is in (the global one
/// outside any `install`).
pub fn fft2_batch(data: &mut [Complex32], n_planes: usize, n: usize, inverse: bool) -> Result<(), String> {
    check_stack(data.len(), n_planes, n)?;
    let plans = Plans::new(n, inverse);
    let scale = 1.0f32 / (n * n) as f32;
    data.par_chunks_mut(n * n).for_each_init(
        || make_buffers(n, &plans),
        |bufs, plane| one_plane(plane, n, inverse, scale, &plans, bufs),
    );
    Ok(())
}

/// The same transform on the calling thread alone, touching no rayon pool.  This is
/// `nthreads=1`: a pool of one thread is *shared*, so N Python threads each calling
/// through it would queue behind that one worker; running inline lets N callers be N
/// concurrent transforms.
pub fn fft2_batch_serial(data: &mut [Complex32], n_planes: usize, n: usize, inverse: bool) -> Result<(), String> {
    check_stack(data.len(), n_planes, n)?;
    let plans = Plans::new(n, inverse);
    let scale = 1.0f32 / (n * n) as f32;
    let mut bufs = make_buffers(n, &plans);
    for plane in data.chunks_mut(n * n) {
        one_plane(plane, n, inverse, scale, &plans, &mut bufs);
    }
    Ok(())
}

/// A forward transformer for planes handed in one at a time: the plan and the buffers are
/// made once and every plane runs exactly `one_plane` (the same arithmetic as the stack
/// entries, so the bits are those of `fft2_batch_serial`).  Used by `modelfft.rs`, which
/// builds each plane just before transforming it.
pub struct SerialPlanes {
    n: usize,
    plans: Plans,
    bufs: (Vec<Complex32>, Vec<Complex32>, Vec<Complex32>),
}

impl SerialPlanes {
    pub fn forward(n: usize) -> Result<SerialPlanes, String> {
        check_stack(n * n, 1, n)?;
        let plans = Plans::new(n, false);
        let bufs = make_buffers(n, &plans);
        Ok(SerialPlanes { n, plans, bufs })
    }

    pub fn transform(&mut self, plane: &mut [Complex32]) {
        assert_eq!(plane.len(), self.n * self.n);
        one_plane(plane, self.n, false, 1.0, &self.plans, &mut self.bufs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn delta(n: usize) -> Vec<Complex32> {
        let mut d = vec![Complex32::default(); n * n];
        d[0] = Complex32::new(1.0, 0.0);
        d
    }

    #[test]
    fn a_delta_transforms_to_a_constant_plane() {
        // The DC of a unit delta at the origin is 1 in every cell: this pins both the
        // sign convention and the *absence* of forward scaling.  A round-trip test
        // cannot see a normalisation error, because it cancels.
        let n = 8;
        let mut d = delta(n);
        fft2_batch(&mut d, 1, n, false).unwrap();
        for (i, v) in d.iter().enumerate() {
            assert!(
                (v.re - 1.0).abs() < 1e-5 && v.im.abs() < 1e-5,
                "cell {} = {:?}, expected 1+0i",
                i,
                v
            );
        }
    }

    #[test]
    fn a_constant_plane_transforms_to_a_scaled_delta() {
        let n = 8;
        let mut c = vec![Complex32::new(1.0, 0.0); n * n];
        fft2_batch(&mut c, 1, n, false).unwrap();
        let want = (n * n) as f32;
        assert!((c[0].re - want).abs() < 1e-3, "DC = {:?}, expected {}", c[0], want);
        for (i, v) in c.iter().enumerate().skip(1) {
            assert!(v.norm() < 1e-3, "cell {} = {:?}, expected 0", i, v);
        }
    }

    #[test]
    fn the_inverse_is_normalised_like_numpy() {
        // numpy's ifft2 divides by N; rustfft's inverse does not, so this is the test
        // that catches a missing 1/N -- which a round trip would happily hide.
        let n = 8;
        let mut d = delta(n);
        fft2_batch(&mut d, 1, n, false).unwrap();
        fft2_batch(&mut d, 1, n, true).unwrap();
        assert!(
            (d[0].re - 1.0).abs() < 1e-5 && d[0].im.abs() < 1e-5,
            "round trip gave {:?}, expected the original delta",
            d[0]
        );
        for (i, v) in d.iter().enumerate().skip(1) {
            assert!(v.norm() < 1e-5, "cell {} = {:?}, expected 0 after round trip", i, v);
        }
    }

    #[test]
    fn planes_are_independent() {
        // A stack must transform plane-by-plane; if the region mixed planes the
        // facet machine's per-channel planes would cross-contaminate.
        let n = 4;
        let mut stack = vec![Complex32::default(); 3 * n * n];
        stack[0] = Complex32::new(1.0, 0.0);              // plane 0: delta
        for i in 0..n * n {
            stack[n * n + i] = Complex32::new(2.0, 0.0);  // plane 1: constant 2
        }                                                  // plane 2: zeros
        fft2_batch(&mut stack, 3, n, false).unwrap();
        for i in 0..n * n {
            assert!((stack[i].re - 1.0).abs() < 1e-4, "plane 0 cell {} = {:?}", i, stack[i]);
            let want = if i == 0 { 2.0 * (n * n) as f32 } else { 0.0 };
            assert!(
                (stack[n * n + i].re - want).abs() < 1e-3,
                "plane 1 cell {} = {:?}, expected {}",
                i,
                stack[n * n + i],
                want
            );
            assert!(stack[2 * n * n + i].norm() < 1e-6, "plane 2 cell {} should stay zero", i);
        }
    }

    #[test]
    fn a_mismatched_length_is_refused_rather_than_read_past() {
        let mut short = vec![Complex32::default(); 3];
        let err = fft2_batch(&mut short, 2, 4, false).unwrap_err();
        assert!(err.contains("does not match"), "unexpected error: {}", err);
    }

    #[test]
    fn serial_and_parallel_entries_are_bit_identical() {
        // the serial entry (`nthreads=1`) must produce the same bits as the rayon one,
        // forward and inverse, on a power of two, an odd and a prime-ish side
        for &n in &[8usize, 9, 31, 50] {
            for &inverse in &[false, true] {
                let mut a: Vec<Complex32> = (0..3 * n * n)
                    .map(|i| Complex32::new(((i * 7919) % 101) as f32 - 50.0, ((i * 104729) % 89) as f32 - 44.0))
                    .collect();
                let mut b = a.clone();
                fft2_batch(&mut a, 3, n, inverse).unwrap();
                fft2_batch_serial(&mut b, 3, n, inverse).unwrap();
                let same = a.iter().zip(&b).all(|(x, y)| {
                    x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits()
                });
                assert!(same, "n={} inverse={}: serial differs from parallel", n, inverse);
            }
        }
    }

    #[test]
    fn the_serial_entry_refuses_a_mismatched_length() {
        let mut short = vec![Complex32::default(); 3];
        assert!(fft2_batch_serial(&mut short, 2, 4, false).unwrap_err().contains("does not match"));
    }
}
