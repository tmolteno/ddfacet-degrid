//! One HMP (MSMF) minor-cycle step in the NNLS solver mode, GIL-free (DDFacet#56 Phase 3b).
//!
//! The SSD3 island init runs an HMP minor cycle per island, from twelve threads at once.  After
//! Phase 3a it ran at ~1.5 cores: every minor iteration was ~1.6 ms of GIL-held Python
//! (`ClassMultiScaleMachine.GiveLocalSM` in its `SolverMode="NNLS"` branch, then
//! `ClassImageDeconvMachineMSMF.SubStep`).  `pyHMPNNLSStep` (DDFacet's wrapper) is that iteration body -- the
//! local NNLS fit of the basis cube to the dirty patch, the scale choice, the flux
//! normalisation, the gain and the residual update -- in one call that holds the GIL only to
//! borrow its arrays.  The peak search, the stopping logic and the model-dictionary append stay
//! in Python, unchanged.
//!
//! # Same bits as the Python it replaces
//!
//! The step is a chain of thresholded choices (the sign flip, the chosen scale, the regularised
//! fall-back), and a minor cycle feeds each residual into the next peak search, so a one-ULP
//! difference anywhere eventually picks a different component.  The port therefore reproduces
//! the numpy/scipy arithmetic exactly rather than approximately, and the differential tests
//! (`FastUnitTests/TestHMPNNLSStepRust.py`) compare bits:
//!
//! * **NNLS** is a line-for-line translation of scipy's `__nnls` (`scipy/optimize/src/nnls.c`,
//!   scipy 1.15+), and it calls the *same* BLAS/LAPACK routines scipy calls (`ddot`, `dnrm2`,
//!   `dlarfgp`, `dlarf`, `dlartgp`), through the function pointers scipy itself exports in
//!   `scipy.linalg.cython_blas` / `cython_lapack`.  OpenBLAS picks its kernels per CPU, so no
//!   reimplementation could match them everywhere; calling them does.
//! * **`np.dot(BM, x)`** is numpy's `cblas_dgemv` on the `float64` copy of `BM`, called through
//!   numpy's own OpenBLAS (found by symbol from numpy's extension).  The copy keeps BM's memory
//!   layout and numpy picks `RowMajor` or `ColMajor` from it, which selects a different kernel
//!   and summation order: a clipped box's BM is the fresh `np.float32(...T)` of GiveBasisMatrix
//!   (Fortran order), the cached full-box BM is whatever the cache holds, so the caller passes
//!   its layout.  (Getting this wrong moves the `float64` solution by an ULP now and then -- the
//!   model stores it as `float32`, which hid it from an end-to-end replay; the step-level test
//!   caught it.)
//! * **Reductions** follow numpy: a 1-D `sum` is numpy's pairwise summation ([`np_sum`]), a
//!   `sum(axis=0)` over the channel axis is sequential, `max` propagates NaN, `mean` of `float32`
//!   is the `float32` pairwise sum divided by the count.
//! * **dtypes** follow numpy's promotions step by step (the comments name each one): the patch
//!   is `float64`, the weights and the basis are `float32` and their product is rounded to
//!   `float32` before scipy's `float64` copy, the model patch is `float32` throughout.
//!
//! The Python caller (`ClassMultiScaleMachine.GiveLocalSMAndSubtract`) falls back to the
//! Python path for anything this does not cover: another solver mode, `Repr="FT"`, more than one
//! polarisation, the clean-solution dump, a non-`float32` Jones norm, a peak mode other than
//! `normal`, or BLAS pointers it cannot find.
//!
//! # What it no longer computes
//!
//! The Python path built, per iteration, the full `BMT_BM_inv` (a `float64` Gram matrix and an
//! SVD inverse) whenever the PSF box was clipped by the island edge -- always, on SSD3 islands --
//! though the NNLS branch never reads it; it formed the whole `nbasis x nch x N x N` weighted sum
//! although only the window overlapping the dirty image is subtracted (the per-channel maxima
//! still need the whole box, so they are taken in the same pass, row by row); and it computed a
//! convolved model it then discarded.  None of those values reach a result.
//!
//! # Safety
//!
//! The arrays are borrowed through the numpy crate's guards, which stay alive across
//! `py.detach`, so no other thread can free or write them meanwhile.  The BLAS/LAPACK calls go
//! through raw function pointers, validated non-null and given buffers whose lengths are checked
//! against every index the translated scipy code uses.


use ndarray::{s, ArrayView1, ArrayView2, ArrayView4, ArrayViewMut4};

use std::os::raw::{c_char, c_int};


pub type DdotFn = unsafe extern "C" fn(*const c_int, *const f64, *const c_int, *const f64, *const c_int) -> f64;
pub type Dnrm2Fn = unsafe extern "C" fn(*const c_int, *const f64, *const c_int) -> f64;
pub type DlarfgpFn = unsafe extern "C" fn(*const c_int, *mut f64, *mut f64, *const c_int, *mut f64);
#[rustfmt::skip]
pub type DlarfFn = unsafe extern "C" fn(*const c_char, *const c_int, *const c_int, *const f64, *const c_int,
                                    *const f64, *mut f64, *const c_int, *mut f64);
pub type DlartgpFn = unsafe extern "C" fn(*mut f64, *mut f64, *mut f64, *mut f64, *mut f64);
#[rustfmt::skip]
pub type Dgemv64Fn = unsafe extern "C" fn(c_int, c_int, i64, i64, f64, *const f64, i64, *const f64, i64,
                                      f64, *mut f64, i64);
#[rustfmt::skip]
pub type Dgemv32Fn = unsafe extern "C" fn(c_int, c_int, c_int, c_int, f64, *const f64, c_int, *const f64,
                                      c_int, f64, *mut f64, c_int);

pub const CBLAS_ROW_MAJOR: c_int = 101;
pub const CBLAS_COL_MAJOR: c_int = 102;
pub const CBLAS_NO_TRANS: c_int = 111;

#[derive(Clone, Copy)]
pub enum Gemv {
    Ilp64(Dgemv64Fn),
    Lp64(Dgemv32Fn),
}

/// The BLAS/LAPACK entry points the step calls: scipy's (for the NNLS, as scipy's `nnls` does)
/// and numpy's `cblas_dgemv` (for `np.dot`).  Built once per process in Python
/// (`DDFacet/Imager/MSMF/HMPRust.py`) from addresses it looks up.
pub struct HmpBlas {
    pub ddot: DdotFn,
    pub dnrm2: Dnrm2Fn,
    pub dlarfgp: DlarfgpFn,
    pub dlarf: DlarfFn,
    pub dlartgp: DlartgpFn,
    pub gemv: Gemv,
}

impl HmpBlas {
    /// `y = A @ x`, `A` `m x k` (`m, k > 1`) stored row-major, or column-major with
    /// `col_major` -- numpy's `np.dot` for a C-contiguous A (`cblas_dgemv(RowMajor, NoTrans,
    /// lda=k)`) or an F-contiguous one (`ColMajor, NoTrans, lda=m`).  The two run different
    /// OpenBLAS kernels with different summation orders, so the layout must be the caller's.
    pub fn dgemv(&self, col_major: bool, m: usize, k: usize, a: &[f64], x: &[f64], y: &mut [f64]) {
        assert!(a.len() >= m * k && x.len() >= k && y.len() >= m);
        let (order, lda) = if col_major { (CBLAS_COL_MAJOR, m.max(1)) } else { (CBLAS_ROW_MAJOR, k.max(1)) };
        // SAFETY: lengths checked above; numpy calls this with the same arguments.
        unsafe {
            match self.gemv {
                Gemv::Ilp64(f) => f(order, CBLAS_NO_TRANS, m as i64, k as i64, 1.0,
                                    a.as_ptr(), lda as i64, x.as_ptr(), 1, 0.0, y.as_mut_ptr(), 1),
                Gemv::Lp64(f) => f(order, CBLAS_NO_TRANS, m as c_int, k as c_int, 1.0,
                                   a.as_ptr(), lda as c_int, x.as_ptr(), 1, 0.0, y.as_mut_ptr(), 1),
            }
        }
    }
}

#[derive(Debug, PartialEq)]
pub enum NnlsError {
    /// scipy: `RuntimeError("Maximum number of iterations reached.")`
    MaxIter,
    /// scipy: `np.asarray_chkfinite` -> `ValueError("array must not contain infs or NaNs")`
    NotFinite,
}

/// scipy's `__nnls`, translated statement by statement (same names, same order, same BLAS
/// calls).  `a` is column-major `m x n` and is overwritten, as is `b`.  Returns `(x, rnorm)`.
/// The index loops are kept as scipy writes them, so the two can be read side by side.
#[allow(clippy::many_single_char_names, clippy::needless_range_loop)]
pub fn nnls(
    blas: &HmpBlas,
    m: usize,
    n: usize,
    a: &mut [f64],
    b: &mut [f64],
    maxiter: usize,
) -> Result<(Vec<f64>, f64), NnlsError> {
    assert!(a.len() == m * n && b.len() == m);
    if !a.iter().chain(b.iter()).all(|v| v.is_finite()) {
        return Err(NnlsError::NotFinite);
    }
    let mut x = vec![0.0f64; n];
    if m == 0 || n == 0 {
        return Ok((x, 0.0));
    }
    let mut w = vec![0.0f64; n];
    let mut zz = vec![0.0f64; m];
    let mut indices: Vec<usize> = (0..n).collect();
    let one: c_int = 1;
    let side_l = c"L".as_ptr();
    let (mut indz, mut iteration, mut izmax) = (0usize, 0usize, 0usize);
    let mut jj = 0usize;
    let mut tau = 0.0f64;
    let mut pivot;
    let mut tmp_work = 0.0f64;
    let mut info_maxiter = false;
    let mi = m as c_int;

    'outer: while indz < m.min(n) {
        // w[indices[indz:]] = A[indz:m, indices[indz:]] @ b[indz:m]
        for i in indz..n {
            let j = indices[i];
            let tmpint = mi - indz as c_int;
            // SAFETY: column j spans a[j*m .. (j+1)*m]; indz < m.
            w[j] = unsafe { (blas.ddot)(&tmpint, a.as_ptr().add(indz + j * m), &one, b.as_ptr().add(indz), &one) };
        }
        let (iz, j) = loop {
            let mut wmax = 0.0f64;
            for k in indz..n {
                let j = indices[k];
                if w[j] > wmax {
                    wmax = w[j];
                    izmax = k;
                }
            }
            if wmax <= 0.0 {
                break 'outer;
            }
            let iz = izmax;
            let j = indices[iz];
            pivot = a[indz + j * m];
            let tmpint = mi - indz as c_int;
            // SAFETY: a[indz+1+j*m ..] has m-indz-1 elements left in column j (dlarfgp reads n-1).
            unsafe { (blas.dlarfgp)(&tmpint, &mut pivot, a.as_mut_ptr().add(indz + 1 + j * m), &one, &mut tau) };
            let unorm = if indz > 0 {
                let ni = indz as c_int;
                // SAFETY: a[j*m .. j*m+indz] lies in column j.
                unsafe { (blas.dnrm2)(&ni, a.as_ptr().add(j * m), &one) }
            } else {
                0.0
            };
            let spacing = if unorm > 0.0 { libc_nextafter(unorm, 2.0 * unorm) - unorm } else { 0.0 };
            if pivot.abs() > 100.0 * spacing {
                zz.copy_from_slice(b);
                let tmpint = mi - indz as c_int;
                let pivot2 = a[indz + j * m];
                a[indz + j * m] = 1.0;
                // SAFETY: v = column j from row indz (m-indz long), c = zz[indz..] (m-indz long).
                unsafe {
                    (blas.dlarf)(side_l, &tmpint, &one, a.as_ptr().add(indz + j * m), &one, &tau,
                                 zz.as_mut_ptr().add(indz), &tmpint, &mut tmp_work)
                };
                let ztest = zz[indz] / pivot;
                if ztest > 0.0 {
                    break (iz, j);
                } else {
                    a[indz + j * m] = pivot2;
                }
            }
            w[j] = 0.0;
        };
        b.copy_from_slice(&zz);
        indices[iz] = indices[indz];
        indices[indz] = j;
        indz += 1;
        if indz < n {
            let tmpint = mi - indz as c_int + 1;
            for k in indz..n {
                jj = indices[k];
                // SAFETY: both columns from row indz-1 hold m-indz+1 elements.
                unsafe {
                    (blas.dlarf)(side_l, &tmpint, &one, a.as_ptr().add(indz - 1 + j * m), &one, &tau,
                                 a.as_mut_ptr().add(indz - 1 + jj * m), &tmpint, &mut tmp_work)
                };
            }
        }
        a[indz - 1 + j * m] = pivot;
        if indz < m {
            for i in indz..m {
                a[j * m + i] = 0.0;
            }
        }
        w[j] = 0.0;

        solve_triangular(a, m, &indices, indz, &mut zz, &mut jj);

        // ****** Inner loop ******
        loop {
            iteration += 1;
            if iteration >= maxiter {
                info_maxiter = true;
                break 'outer;
            }
            let mut alpha = 2.0f64;
            for ip in 0..indz {
                let k = indices[ip];
                if zz[ip] <= 0.0 {
                    let t = -x[k] / (zz[ip] - x[k]);
                    if alpha > t {
                        alpha = t;
                        jj = ip;
                    }
                }
            }
            if alpha == 2.0 {
                break;
            }
            for ip in 0..indz {
                let k = indices[ip];
                x[k] += alpha * (zz[ip] - x[k]);
            }
            let mut i = indices[jj];
            loop {
                x[i] = 0.0;
                if jj != indz - 1 {
                    jj += 1;
                    for j in jj..indz {
                        let ii = indices[j];
                        indices[j - 1] = ii;
                        let (mut cc, mut ss) = (0.0f64, 0.0f64);
                        // SAFETY: f and r alias a[j-1+ii*m] exactly as in scipy; g is a[j+ii*m].
                        unsafe {
                            let p = a.as_mut_ptr();
                            (blas.dlartgp)(p.add(j - 1 + ii * m), p.add(j + ii * m), &mut cc, &mut ss, p.add(j - 1 + ii * m))
                        };
                        a[j + ii * m] = 0.0;
                        for k in 0..n {
                            if k != ii {
                                let tmp = a[j - 1 + k * m];
                                a[j - 1 + k * m] = cc * tmp + ss * a[j + k * m];
                                a[j + k * m] = -ss * tmp + cc * a[j + k * m];
                            }
                        }
                        let tmp = b[j - 1];
                        b[j - 1] = cc * tmp + ss * b[j];
                        b[j] = -ss * tmp + cc * b[j];
                    }
                }
                indz -= 1;
                indices[indz] = i;
                if indz == 0 {
                    // scipy's C would go on to index indices[-1]; the newly added column always
                    // has a positive ztest, so the set never empties here -- stop rather than
                    // read out of bounds if it ever does.
                    break;
                }
                let mut nobreak = false;
                jj = 0;
                while jj < indz {
                    i = indices[jj];
                    if x[i] <= 0.0 {
                        break;
                    }
                    if jj == indz - 1 {
                        nobreak = true;
                    }
                    jj += 1;
                }
                if nobreak {
                    break;
                }
            }
            zz.copy_from_slice(b);
            solve_triangular(a, m, &indices, indz, &mut zz, &mut jj);
        }
        for k in 0..indz {
            x[indices[k]] = zz[k];
        }
    }
    if info_maxiter {
        return Err(NnlsError::MaxIter);
    }
    let rnorm = if indz < m {
        let tmpint = mi - indz as c_int;
        // SAFETY: b[indz..m].
        unsafe { (blas.dnrm2)(&tmpint, b.as_ptr().add(indz), &one) }
    } else {
        0.0
    };
    Ok((x, rnorm))
}

/// scipy's "solve the permuted triangular system, store in zz" block; `jj` is scipy's variable,
/// which the block leaves set (the caller's next use reads it).
pub fn solve_triangular(a: &[f64], m: usize, indices: &[usize], indz: usize, zz: &mut [f64], jj: &mut usize) {
    for k in 0..indz {
        let ip = indz - 1 - k;
        if k != 0 {
            for i in 0..=ip {
                zz[i] -= a[i + *jj * m] * zz[ip + 1];
            }
        }
        *jj = indices[ip];
        zz[ip] /= a[ip + *jj * m];
    }
}

/// C's `nextafter` for the one use scipy makes of it (`unorm > 0`, towards `2*unorm`).
pub fn libc_nextafter(x: f64, toward: f64) -> f64 {
    if x.is_nan() || toward.is_nan() {
        return f64::NAN;
    }
    if x == toward {
        return toward;
    }
    if toward > x { x.next_up() } else { x.next_down() }
}

/// numpy's pairwise summation (`@TYPE@_pairwise_sum`), as `np.sum` of a contiguous 1-D array.
pub fn np_sum<T: Copy + std::ops::Add<Output = T> + Default>(a: &[T]) -> T {
    let n = a.len();
    if n < 8 {
        let mut res = T::default();
        for &v in a {
            res = res + v;
        }
        res
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] = r[j] + a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res = res + a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        np_sum(&a[..n2]) + np_sum(&a[n2..])
    }
}

/// `np.max` (NaN-propagating) of a non-empty iterator.
pub fn np_max<I: Iterator<Item = f64>>(mut it: I) -> f64 {
    let mut m = it.next().expect("np_max of an empty array");
    for v in it {
        if m.is_nan() {
            break;
        }
        if v.is_nan() || v > m {
            m = v;
        }
    }
    m
}

pub fn np_max_f32(row: &[f32], mut m: f32) -> f32 {
    for &v in row {
        if m.is_nan() {
            return m;
        }
        if v.is_nan() || v > m {
            m = v;
        }
    }
    m
}

pub fn np_sign(v: f64) -> f64 {
    if v > 0.0 {
        1.0
    } else if v < 0.0 {
        -1.0
    } else if v == 0.0 {
        0.0
    } else {
        f64::NAN
    }
}

/// `ToolsDir.GiveEdges._axis_edges` -> (main0, main1, facet0, facet1).
pub fn axis_edges(center: i64, n_main: i64, n_facet: i64) -> (usize, usize, usize, usize) {
    let lo = center - n_facet / 2;
    let main0 = lo.max(0);
    let facet0 = main0 - lo;
    let hi = center + n_facet / 2;
    let main1 = (n_main - 1).min(hi) + 1;
    let facet1 = n_facet - (hi - (main1 - 1));
    (main0 as usize, main1 as usize, facet0 as usize, facet1 as usize)
}

/// Everything one step reads, borrowed from the machines' numpy arrays.
pub struct StepIn<'a> {
    pub jones: Option<ArrayView4<'a, f32>>,     // DicoDirty["JonesNorm"] (nch, 1, NX, NY)
    pub band_weights: ArrayView1<'a, f32>,       // deconv machine's _band_weights.ravel() (nch)
    pub scales: ArrayView4<'a, f32>,             // CubePSFScales (nbasis, nch, N, N)
    pub sub_cube: ArrayView4<'a, f32>,           // DicoBasisMatrix["CubePSF"] (nbasis, nch, n1, n1)
    pub sub_weight: ArrayView4<'a, f32>,         // DicoBasisMatrix["WeightFunction"] (nch, 1, n1, n1)
    pub wchan: ArrayView1<'a, f32>,              // np.float32(WeightChansImages).ravel() (nch)
    pub index_scales: ArrayView2<'a, i64>,       // IndexScales (nscales, nalpha)
    pub sum_flux_scales: ArrayView1<'a, f64>,    // SumFluxScales (nscales)
    pub gain: f32,
    /// the layout of `DicoBasisMatrix["BM"]`, which `np.dot` uses when the basis box is not
    /// clipped (a clipped box's BM is built fresh by GiveBasisMatrix: always column-major)
    pub full_bm_c_contiguous: bool,
    pub x: usize,
    pub y: usize,
}

/// One iteration: `GiveLocalSM` (NNLS branch), `LocalSM *= gain`, `SubStep`.  Returns
/// `Sol*factInvert`, which the caller appends to the model machine.  `mean` is None when the
/// deconvolution machine's mean image is its cube (then `SubStep` does not update it).
pub fn nnls_step(
    blas: &HmpBlas,
    inp: &StepIn,
    cube: &mut ArrayViewMut4<f32>,
    mean: Option<&mut ArrayViewMut4<f32>>,
) -> Result<Vec<f64>, String> {
    let (nch, npol, nx0, ny0) = cube.dim();
    let (nb, nch_s, nfull, nfull_y) = inp.scales.dim();
    let (nb_s, nch_c, n1, n1y) = inp.sub_cube.dim();
    if npol != 1 || nch_s != nch || nch_c != nch || nb_s != nb || nfull != nfull_y || n1 != n1y {
        return Err(format!("HMP step: inconsistent shapes cube {:?} scales {:?} sub {:?}",
                           cube.dim(), inp.scales.dim(), inp.sub_cube.dim()));
    }
    if inp.sub_weight.dim() != (nch, 1, n1, n1) || inp.wchan.len() != nch || inp.band_weights.len() != nch {
        return Err("HMP step: weight shapes do not match the cube".into());
    }
    let (x, y) = (inp.x, inp.y);
    if x >= nx0 || y >= ny0 {
        return Err(format!("HMP step: peak ({x}, {y}) outside the {nx0}x{ny0} image"));
    }

    // JonesNorm[:, :, x, y] (float32; ones when absent) and its float32 sqrt.
    let sqrt_jn: Vec<f32> = (0..nch)
        .map(|c| inp.jones.as_ref().map_or(1.0f32, |j| j[[c, 0, x, y]]).sqrt())
        .collect();

    // GiveLocalSM: the dirty patch under the (clipped) basis box.
    let (x0d, _, x0s, x1s) = axis_edges(x as i64, nx0 as i64, n1 as i64);
    let (y0d, _, y0s, y1s) = axis_edges(y as i64, ny0 as i64, n1 as i64);
    let (nxp, nyp) = (x1s - x0s, y1s - y0s);
    let npix = nxp * nyp;
    let m = nch * npix;

    // dirtyVec = float64(_Dirty[...]) / sqrt(JonesNorm)       (float64 / float64(float32))
    let mut dirty_vec = vec![0.0f64; m];
    for c in 0..nch {
        let sj = sqrt_jn[c] as f64;
        for i in 0..nxp {
            for j in 0..nyp {
                dirty_vec[c * npix + i * nyp + j] = cube[[c, 0, x0d + i, y0d + j]] as f64 / sj;
            }
        }
    }

    // MeanFluxTrue = np.sum(Fpol*W/sqrt(JonesNorm))           (all float32)
    let mft_terms: Vec<f32> = (0..nch).map(|c| (cube[[c, 0, x, y]] * inp.wchan[c]) / sqrt_jn[c]).collect();
    let mut mean_flux_true: f32 = np_sum(&mft_terms);

    // MeanOrigDirty = sum over channels of OrigDirty*WCHAN (float64, channel order); its first
    // largest-|.| pixel decides whether the patch is flipped to positive.
    let mut peak_mod = f64::NEG_INFINITY;
    let mut peak_val = f64::NAN;
    let mut any_nan = false;
    for p in 0..npix {
        let mut v = dirty_vec[p] * inp.wchan[0] as f64;
        for c in 1..nch {
            v += dirty_vec[c * npix + p] * inp.wchan[c] as f64;
        }
        if v.is_nan() {
            any_nan = true;
        } else if v.abs() > peak_mod {
            peak_mod = v.abs();
            peak_val = v;
        }
    }
    if any_nan || npix == 0 {
        return Err("HMP step: the dirty patch has NaNs (np.max would be NaN)".into());
    }
    let reverted = peak_val < 0.0;
    if reverted {
        for v in dirty_vec.iter_mut() {
            *v *= -1.0;
        }
        mean_flux_true *= -1.0;
    }

    // BM (float32 sub-box, row p, column k), W (float32), A = W*BM rounded to float32 then
    // copied to float64 column-major for nnls; y = float64(W)*dirtyVec.
    // numpy's float64 copy of BM keeps BM's layout, which picks the gemv kernel
    let clipped = (nxp, nyp) != (n1, n1);
    let bm_col_major = clipped || !inp.full_bm_c_contiguous;
    let mut bm64 = vec![0.0f64; m * nb];
    let mut acol = vec![0.0f64; m * nb]; // column-major for nnls
    let mut yv = vec![0.0f64; m];
    for c in 0..nch {
        for i in 0..nxp {
            for j in 0..nyp {
                let p = c * npix + i * nyp + j;
                let wv = inp.sub_weight[[c, 0, x0s + i, y0s + j]];
                for k in 0..nb {
                    let bmv = inp.sub_cube[[k, c, x0s + i, y0s + j]];
                    bm64[if bm_col_major { p + k * m } else { p * nb + k }] = bmv as f64;
                    acol[p + k * m] = (wv * bmv) as f64;
                }
                yv[p] = wv as f64 * dirty_vec[p];
            }
        }
    }
    let (mut sol, _) = nnls(blas, m, nb, &mut acol, &mut yv, 3 * nb).map_err(|e| format!("{e:?}"))?;

    // ConvSM = np.dot(BM, Sol): only its per-channel maxima are used.
    let mut conv = vec![0.0f64; m];
    if m < 2 || nb < 2 {
        // numpy takes its scalar/row/column paths there, not gemv; the caller never asks
        return Err(format!("HMP step: a {m} x {nb} basis matrix is not handled"));
    }
    blas.dgemv(bm_col_major, m, nb, &bm64, &sol, &mut conv);

    // Flux per spatial scale -> the chosen scale; mask the solution to it.
    let (nscales, nalpha) = inp.index_scales.dim();
    let mut chosen = 0usize;
    let mut best = f64::NEG_INFINITY;
    for s in 0..nscales {
        let terms: Vec<f64> = (0..nalpha).map(|a| sol[inp.index_scales[[s, a]] as usize]).collect();
        let sum_coef = np_sum(&terms) as f32; // stored in a float32 array
        let wcoef = sum_coef as f64 / inp.sum_flux_scales[s];
        if wcoef.is_nan() {
            chosen = s;
            break;
        }
        if s == 0 || wcoef > best {
            best = wcoef;
            chosen = s;
        }
    }
    let mut keep = vec![0.0f32; nb];
    for a in 0..nalpha {
        keep[inp.index_scales[[chosen, a]] as usize] = 1.0;
    }
    for k in 0..nb {
        sol[k] *= keep[k] as f64;
    }

    let sol_reg0 = mean_flux_true as f64;
    let conv_peak_terms: Vec<f64> = (0..nch)
        .map(|c| np_max(conv[c * npix..(c + 1) * npix].iter().copied()) * inp.wchan[c] as f64)
        .collect();
    let conv_peak = np_sum(&conv_peak_terms);

    // The model patch: the weighted basis sum over the window SubStep subtracts, plus (branch B)
    // the per-channel maxima of the whole box.
    let (x0a, x1a, x0p, _) = axis_edges(x as i64, nx0 as i64, nfull as i64);
    let (y0a, y1a, y0p, _) = axis_edges(y as i64, ny0 as i64, nfull as i64);
    let (wx, wy) = (x1a - x0a, y1a - y0a);
    let mut local = vec![0.0f32; nch * wx * wy];

    let sum_sol = np_sum(&sol);
    let max_abs_sol = np_max(sol.iter().map(|v| v.abs()));
    let mut lsm_scale: Option<f32> = None;
    if np_sign(sol_reg0) != np_sign(sum_sol) || max_abs_sol == 0.0 {
        sol.iter_mut().for_each(|v| *v = 0.0);
        sol[0] = sol_reg0;
        weighted_scale_sum(inp, &sol, x0p, y0p, wx, wy, &mut local, false);
    } else {
        let ratio = (conv_peak / mean_flux_true as f64).abs();
        let coef = if ratio.is_nan() { ratio } else { ratio.min(1.0) };
        for (k, v) in sol.iter_mut().enumerate() {
            let reg = if k == 0 { sol_reg0 } else { 0.0 };
            *v = *v * coef + reg * (1.0 - coef);
        }
        let maxes = weighted_scale_sum(inp, &sol, x0p, y0p, wx, wy, &mut local, true);
        let peak = np_sum(&maxes) / nch as f32;
        let fact = mean_flux_true / peak;
        lsm_scale = Some(fact);
        for v in sol.iter_mut() {
            *v *= fact as f64;
        }
    }
    let fact_invert: f32 = if reverted { -1.0 } else { 1.0 };

    // LocalSM (*= MeanFluxTrue/Peak) *= sqrt(JonesNorm), *factInvert, *gain; SubStep.
    let plane = wx * wy;
    for c in 0..nch {
        for i in 0..wx {
            for j in 0..wy {
                let mut v = local[c * plane + i * wy + j];
                if let Some(f) = lsm_scale {
                    v *= f;
                }
                v *= sqrt_jn[c];
                v *= fact_invert;
                v *= inp.gain;
                let d = &mut cube[[c, 0, x0a + i, y0a + j]];
                *d -= v;
            }
        }
    }
    if let Some(mean) = mean {
        for i in 0..wx {
            for j in 0..wy {
                let (xi, yj) = (x0a + i, y0a + j);
                mean[[0, 0, xi, yj]] = if nch > 1 {
                    let mut acc = cube[[0, 0, xi, yj]] * inp.band_weights[0];
                    for c in 1..nch {
                        acc += cube[[c, 0, xi, yj]] * inp.band_weights[c];
                    }
                    acc
                } else {
                    cube[[0, 0, xi, yj]]
                };
            }
        }
    }
    let fi = fact_invert as f64;
    Ok(sol.iter().map(|v| v * fi).collect())
}

/// `ClassMultiScaleMachine._weightedScaleSum`: sum over the nonzero `float32(Sol[k])` of
/// `CubePSFScales[k]*w[k]`, each product rounded to float32 and added in index order.  Writes
/// the window `[x0p:x0p+wx, y0p:y0p+wy]` into `out` (nch, wx, wy) and, with `want_max`, returns
/// each channel's NaN-propagating max over the whole box.
#[allow(clippy::too_many_arguments)]
pub fn weighted_scale_sum(
    inp: &StepIn,
    sol: &[f64],
    x0p: usize,
    y0p: usize,
    wx: usize,
    wy: usize,
    out: &mut [f32],
    want_max: bool,
) -> Vec<f32> {
    let (_, nch, n, _) = inp.scales.dim();
    let nz: Vec<(usize, f32)> = sol
        .iter()
        .enumerate()
        .map(|(k, &v)| (k, v as f32))
        .filter(|&(_, w)| w != 0.0)
        .collect();
    let mut maxes = vec![0.0f32; nch];
    let mut row = vec![0.0f32; n];
    for c in 0..nch {
        let mut cmax: Option<f32> = None;
        let rows: Box<dyn Iterator<Item = usize>> =
            if want_max { Box::new(0..n) } else { Box::new(x0p..x0p + wx) };
        for i in rows {
            if let Some(&(k0, w0)) = nz.first() {
                let r0 = inp.scales.slice(s![k0, c, i, ..]);
                for (o, &v) in row.iter_mut().zip(r0.iter()) {
                    *o = v * w0;
                }
                for &(k, wk) in &nz[1..] {
                    let rk = inp.scales.slice(s![k, c, i, ..]);
                    for (o, &v) in row.iter_mut().zip(rk.iter()) {
                        *o += v * wk;
                    }
                }
            } else {
                row.iter_mut().for_each(|o| *o = 0.0);
            }
            if want_max {
                cmax = Some(match cmax {
                    None => np_max_f32(&row[1..], row[0]),
                    Some(mv) => np_max_f32(&row, mv),
                });
            }
            if i >= x0p && i < x0p + wx {
                let dst = &mut out[(c * wx + (i - x0p)) * wy..(c * wx + (i - x0p) + 1) * wy];
                dst.copy_from_slice(&row[y0p..y0p + wy]);
            }
        }
        maxes[c] = cmax.unwrap_or(0.0);
    }
    maxes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    pub fn axis_edges_matches_give_edges() {
        // centre well inside: the whole facet
        assert_eq!(axis_edges(50, 101, 21), (40, 61, 0, 21));
        // clipped at the low edge
        assert_eq!(axis_edges(3, 29, 97), (0, 29, 45, 74));
        // clipped at the high edge
        assert_eq!(axis_edges(27, 29, 9), (23, 29, 0, 6));
    }

    #[test]
    fn np_sum_small_and_blocked_orders() {
        let a: Vec<f64> = (0..300).map(|i| ((i * 7919) % 101) as f64 * 0.1 - 3.0).collect();
        // n < 8: left to right from zero
        assert_eq!(np_sum(&a[..5]), (((a[0] + a[1]) + a[2]) + a[3]) + a[4]);
        // 8 <= n <= 128: eight lanes then a fixed tree
        let s = np_sum(&a[..9]);
        let t = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7])) + a[8];
        assert_eq!(s, t);
        // > 128: split at a multiple of 8
        assert_eq!(np_sum(&a), np_sum(&a[..144]) + np_sum(&a[144..]));
    }

    #[test]
    fn np_max_propagates_nan() {
        assert!(np_max([1.0, f64::NAN, 3.0].into_iter()).is_nan());
        assert_eq!(np_max([1.0, 5.0, 3.0].into_iter()), 5.0);
        assert!(np_max_f32(&[1.0, f32::NAN], 0.0).is_nan());
    }

    #[test]
    fn nextafter_steps_up_for_positive() {
        assert_eq!(libc_nextafter(1.0, 2.0), 1.0f64.next_up());
        assert_eq!(libc_nextafter(1.0, 1.0), 1.0);
    }
}
