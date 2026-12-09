//! The imaging-weights uv -> grid-cell index, fused with its two consumers (DDFacet#153 item 4).
//!
//! `ClassVisServer._uv_to_index_block` turned a block of 39 rows of (u, v) into an
//! `(nrow, nchan)` int32 index with about a dozen numpy passes (each a float64 temporary), and
//! the accumulate and finalize handlers called it ~11.6k times per chunk each.  Two calls per
//! chunk replace those loops, with the GIL released and no blocking:
//!
//! * `pyUVToIndexAccumulate`: uv -> cell index -> `grid[index] += weight` (non-zero weights),
//! * `pyUVToIndexDivide`: uv -> cell index -> `weight /= grid[index]`.
//!
//! **Bit-identical to the numpy path** (the callers and the tests rely on it).  The index of
//! element `(row, ch)` is, in numpy's order and dtypes,
//!
//! ```text
//! if v[row] < 0 { u, v = u * -1, v * -1 }                         // in place, on the caller's uv
//! xf = ((u * freq[ch]) / 299792458) / cell      (float64; each operation rounded, no fusing)
//! yf = ((v * freq[ch]) / 299792458) / cell
//! x  = int32(floor(xf)) + xymax                 (int32, wrapping)
//! y  = int32(floor(yf))
//! index = y * npixx + x [+ chanoff[ch]]         (int32, wrapping)
//! ```
//!
//! `int32(floor(..))` is numpy's `astype(int32)`: a C cast, which for a value outside the int32
//! range (or NaN) is undefined and differs between the architectures: x86_64's `cvttsd2si`
//! gives `i32::MIN`, aarch64's `fcvtzs` saturates and maps NaN to 0.  `np_floor_i32` reproduces
//! each (`cfg(target_arch)`), so even a garbage index is the one numpy makes.  `chanoff` is
//! `chanmap * npix` truncated to int32 (numpy adds the int64 product into the int32 index with
//! `same_kind` casting, which keeps the low 32 bits); it is `None` for one band.
//!
//! **Accumulate order.**  The numpy path called the Rust accumulator once per block, in row
//! order, and that accumulator adds every cell's addends in input order (row-major over rows and
//! channels).  Here the additions are one serial loop in the same row-major order, onto the same
//! float64 cells, `grid[i] += f64::from(w)`, and zero weights (+-0.0) are skipped, as before.
//! NaN weights are not zero and are added.  The index is computed in parallel per block of rows
//! (it is independent per element) and the scatter is serial, so the per-cell order is fixed.
//! An index outside the grid with a non-zero weight is the error the old accumulator raised
//! (`weight grid index N out of range`, N the index as `usize`, so a negative one is huge).
//!
//! **Divide.**  `index[weights == 0] = 0`, then `index[index >= len] = 0` (a negative index is
//! numpy's negative indexing, an error below `-len`), then `weight[i] = f32(f64(weight[i]) /
//! grid[index])`: numpy divides a float32 array in place by a float64 array in float64 and
//! rounds to float32.  Every element is divided, zero weights too (`0 / grid[0]`, NaN if the
//! cell is empty), as numpy does.  Rows are independent, so they run on rayon.

use rayon::prelude::*;
use std::hint::black_box;
use ndarray_view::ViewMut2;


pub const CC: f64 = 299792458.0;

/// numpy's `np.floor(x).astype(np.int32)` for one float64, including what the C cast does outside
/// the int32 range (see the module comment).
#[inline(always)]
pub fn np_floor_i32(x: f64) -> i32 {
    if (-2147483648.0..2147483648.0).contains(&x) {
        let t = x as i32; // truncates toward zero; in range here
        if (t as f64) > x {
            t - 1
        } else {
            t
        }
    } else {
        out_of_range_i32(x)
    }
}

#[cold]
#[inline(never)]
pub fn out_of_range_i32(x: f64) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        let _ = x;
        i32::MIN // cvttsd2si "integer indefinite", for NaN as well
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        // fcvtzs saturates, NaN -> 0; floor() does not move a value beyond the range
        if x.is_nan() {
            0
        } else if x > 0.0 {
            i32::MAX
        } else {
            i32::MIN
        }
    }
}

/// The geometry of the weight grid, as the handlers compute it.
pub struct Geom<'a> {
    pub freqs: &'a [f64],
    pub cell: f64,
    pub xymax: i32,
    pub npixx: i32,
    pub chanoff: Option<&'a [i32]>,
}

/// The index of every channel of one row.  `tx`, `ty` are scratch of length nch.
#[inline]
pub fn row_index(u: f64, v: f64, g: &Geom, tx: &mut [f64], ty: &mut [f64], out: &mut [i32]) {
    // two vectorisable passes (multiply, divide, divide), then the scalar conversion
    for (t, &f) in tx.iter_mut().zip(g.freqs) {
        *t = ((u * f) / CC) / g.cell;
    }
    for (t, &f) in ty.iter_mut().zip(g.freqs) {
        *t = ((v * f) / CC) / g.cell;
    }
    match g.chanoff {
        None => {
            for ((o, &xf), &yf) in out.iter_mut().zip(tx.iter()).zip(ty.iter()) {
                let x = np_floor_i32(xf).wrapping_add(g.xymax);
                let y = np_floor_i32(yf);
                *o = y.wrapping_mul(g.npixx).wrapping_add(x);
            }
        }
        Some(off) => {
            for (((o, &xf), &yf), &of) in out.iter_mut().zip(tx.iter()).zip(ty.iter()).zip(off) {
                let x = np_floor_i32(xf).wrapping_add(g.xymax);
                let y = np_floor_i32(yf);
                *o = y.wrapping_mul(g.npixx).wrapping_add(x).wrapping_add(of);
            }
        }
    }
}

/// `uv[uv[:, 1] < 0] *= -1`, in place; returns the flipped (u, v) of every row.
pub fn flip_rows(uv: &mut ndarray_view::ViewMut2) -> Vec<[f64; 2]> {
    let n = uv.nrows();
    let neg = black_box(-1.0f64); // a real multiply, as numpy does (NaN payloads)
    let mut out = Vec::with_capacity(n);
    for r in 0..n {
        let (mut u, mut v) = (uv.get(r, 0), uv.get(r, 1));
        if v < 0.0 {
            u *= neg;
            v *= neg;
            uv.set(r, 0, u);
            uv.set(r, 1, v);
        }
        out.push([u, v]);
    }
    out
}

/// A minimal strided mutable (n, 2) view, so the kernel's core is testable without Python.
pub mod ndarray_view {
    pub struct ViewMut2<'a> {
        pub data: &'a mut [f64],
        pub rs: usize, // row stride in elements
        pub cs: usize, // column stride in elements
        pub n: usize,
    }
    impl ViewMut2<'_> {
        #[inline]
        pub fn nrows(&self) -> usize {
            self.n
        }
        #[inline]
        pub fn get(&self, r: usize, c: usize) -> f64 {
            self.data[r * self.rs + c * self.cs]
        }
        #[inline]
        pub fn set(&mut self, r: usize, c: usize, v: f64) {
            self.data[r * self.rs + c * self.cs] = v;
        }
    }
}

pub const BLOCK_ELEMS: usize = 1 << 18;

/// The accumulate pass over one chunk.  `w` is `(nrow, nch)` row-major.
pub fn accumulate_core(grid: &mut [f64], uv: &mut ViewMut2, w: &[f32], nch: usize, g: &Geom) -> Result<(), String> {
    let nrow = uv.nrows();
    if w.len() != nrow * nch {
        return Err(format!("weights have {} elements, expected {} x {}", w.len(), nrow, nch));
    }
    let uvf = flip_rows(uv);
    let rows_per = (BLOCK_ELEMS / nch.max(1)).max(1);
    let mut idx = vec![0i32; rows_per * nch];
    let glen = grid.len();
    let mut r0 = 0;
    while r0 < nrow {
        let r1 = (r0 + rows_per).min(nrow);
        let nb = r1 - r0;
        let ib = &mut idx[..nb * nch];
        ib.par_chunks_mut(nch)
            .zip(uvf[r0..r1].par_iter())
            .for_each_init(
                || (vec![0f64; nch], vec![0f64; nch]),
                |(tx, ty), (out, uvr)| row_index(uvr[0], uvr[1], g, tx, ty, out),
            );
        // serial, in input order: each cell's addends arrive in the old accumulator's order
        let wb = &w[r0 * nch..r1 * nch];
        for (&wv, &ix) in wb.iter().zip(ib.iter()) {
            if wv != 0.0 {
                let ig = ix as usize; // i32 -> usize sign-extends, as the old `*idx as usize`
                if ig >= glen {
                    return Err(format!("weight grid index {} out of range", ig));
                }
                grid[ig] += wv as f64;
            }
        }
        r0 = r1;
    }
    Ok(())
}

/// The finalize pass over one chunk: `w[row, ch] /= grid[index]`.
pub fn divide_core(grid: &[f64], uv: &mut ViewMut2, w: &mut [f32], nch: usize, g: &Geom) -> Result<(), String> {
    let nrow = uv.nrows();
    if w.len() != nrow * nch {
        return Err(format!("weights have {} elements, expected {} x {}", w.len(), nrow, nch));
    }
    let uvf = flip_rows(uv);
    let glen = grid.len() as i64;
    w.par_chunks_mut(nch.max(1))
        .zip(uvf.par_iter())
        .try_for_each_init(
            || (vec![0f64; nch], vec![0f64; nch], vec![0i32; nch]),
            |(tx, ty, ix), (wrow, uvr)| -> Result<(), String> {
                row_index(uvr[0], uvr[1], g, tx, ty, ix);
                for (wv, &i) in wrow.iter_mut().zip(ix.iter()) {
                    let mut i = if *wv == 0.0 { 0i64 } else { i as i64 };
                    if i >= glen {
                        i = 0;
                    }
                    if i < 0 {
                        // numpy's negative indexing
                        let j = i + glen;
                        if j < 0 {
                            return Err(format!("index {} is out of bounds for axis 0 with size {}", i, glen));
                        }
                        i = j;
                    }
                    *wv = (f64::from(*wv) / grid[i as usize]) as f32;
                }
                Ok(())
            },
        )
}

pub struct Args<'a> {
    pub freqs: &'a [f64],
    pub chanoff: Option<&'a [i32]>,
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn lcg(s: &mut u64) -> f64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*s >> 11) as f64) / (1u64 << 53) as f64
    }

    /// The numpy path written out one element at a time.
    #[allow(clippy::neg_multiply)] // numpy multiplies by -1; the reference does the same
    fn ref_index(u: f64, v: f64, f: f64, cell: f64, xymax: i32, npixx: i32, off: i32) -> i32 {
        let (u, v) = if v < 0.0 { (u * -1.0, v * -1.0) } else { (u, v) };
        let fl = |x: f64| -> i32 {
            let fx = x.floor();
            if (-2147483648.0..2147483648.0).contains(&fx) {
                fx as i32
            } else {
                out_of_range_i32(fx)
            }
        };
        let x = fl(((u * f) / CC) / cell).wrapping_add(xymax);
        let y = fl(((v * f) / CC) / cell);
        y.wrapping_mul(npixx).wrapping_add(x).wrapping_add(off)
    }

    #[test]
    fn floor_matches_f64_floor_on_hard_values() {
        let vals: [f64; 19] = [
            0.0, -0.0, 0.5, -0.5, 1.0, -1.0, 2.9999999999999996, -2.0000000000000004, 1e-300, -1e-300, 2147483647.5,
            2147483646.9999998, -2147483648.0, -2147483648.5, -2147483647.5, 4503599627370496.0, -4503599627370497.0,
            0.9999999999999999, -0.9999999999999999,
        ];
        for &x in &vals {
            let fx = x.floor();
            if (-2147483648.0..2147483648.0).contains(&fx) {
                assert_eq!(np_floor_i32(x), fx as i32, "x = {}", x);
            }
        }
        let mut s = 5u64;
        for _ in 0..200_000 {
            let x = (lcg(&mut s) - 0.5) * 4.0e9;
            let fx = x.floor();
            let want = if (-2147483648.0..2147483648.0).contains(&fx) { fx as i32 } else { out_of_range_i32(fx) };
            assert_eq!(np_floor_i32(x), want, "x = {}", x);
        }
    }

    #[test]
    fn out_of_range_follows_the_architecture() {
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 3e9, -3e9, 2147483648.0] {
            let got = np_floor_i32(x);
            #[cfg(target_arch = "x86_64")]
            assert_eq!(got, i32::MIN);
            #[cfg(not(target_arch = "x86_64"))]
            {
                let want = if x.is_nan() { 0 } else if x > 0.0 { i32::MAX } else { i32::MIN };
                assert_eq!(got, want);
            }
        }
    }

    fn setup(nrow: usize, nch: usize) -> (Vec<f64>, Vec<f32>, Vec<f64>) {
        let mut s = 11u64;
        let mut uvw = vec![0f64; nrow * 3];
        for r in 0..nrow {
            for c in 0..3 {
                uvw[r * 3 + c] = (lcg(&mut s) - 0.5) * 8000.0;
            }
        }
        let w: Vec<f32> = (0..nrow * nch)
            .map(|i| if i % 7 == 3 { 0.0 } else { (lcg(&mut s) * 2.0) as f32 })
            .collect();
        let freqs: Vec<f64> = (0..nch).map(|c| 0.9e9 + c as f64 * 1.7e6).collect();
        (uvw, w, freqs)
    }

    const CELL: f64 = 17.8584;

    fn geometry(uvw: &[f64], freqs: &[f64]) -> (i32, i32, usize) {
        let m = uvw.chunks(3).map(|r| r[0].abs().max(r[1].abs())).fold(0.0, f64::max);
        let xymax = (m * freqs[freqs.len() - 1] / CC / CELL).floor() as i32 + 1;
        let npixx = 2 * xymax + 1;
        (xymax, npixx, npixx as usize * (xymax as usize + 1))
    }

    #[test]
    fn accumulate_and_divide_match_the_elementwise_reference_bit_for_bit() {
        for &(nrow, nch, off) in &[(37usize, 5usize, false), (300, 64, true), (1, 3, false), (1100, 17, true)] {
            let (mut uvw, mut w, freqs) = setup(nrow, nch);
            let (xymax, npixx, npix) = geometry(&uvw, &freqs);
            let nb = if off { 3 } else { 1 };
            let offs: Vec<i32> = (0..nch).map(|c| ((c % nb) as i64 * npix as i64) as i32).collect();
            let g = Geom { freqs: &freqs, cell: CELL, xymax, npixx, chanoff: if off { Some(&offs) } else { None } };
            // reference
            let mut rgrid = vec![0f64; npix * nb];
            let mut ruv = uvw.clone();
            for r in 0..nrow {
                for c in 0..nch {
                    let wv = w[r * nch + c];
                    if wv != 0.0 {
                        let i = ref_index(ruv[r * 3], ruv[r * 3 + 1], freqs[c], CELL, xymax, npixx, if off { offs[c] } else { 0 }) as usize;
                        rgrid[i] += wv as f64;
                    }
                }
                if ruv[r * 3 + 1] < 0.0 {
                    ruv[r * 3] *= -1.0;
                    ruv[r * 3 + 1] *= -1.0;
                }
            }
            let mut grid = vec![0f64; npix * nb];
            {
                let mut view = ViewMut2 { data: &mut uvw, rs: 3, cs: 1, n: nrow };
                accumulate_core(&mut grid, &mut view, &w, nch, &g).unwrap();
            }
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&grid), bits(&rgrid));
            assert_eq!(bits(&uvw), bits(&ruv), "uv is flipped in place");
            // finalize
            let mut rw = w.clone();
            for r in 0..nrow {
                for c in 0..nch {
                    let wv = rw[r * nch + c];
                    let mut i = if wv == 0.0 { 0 } else { ref_index(ruv[r * 3], ruv[r * 3 + 1], freqs[c], CELL, xymax, npixx, if off { offs[c] } else { 0 }) as i64 };
                    if i >= grid.len() as i64 {
                        i = 0;
                    }
                    rw[r * nch + c] = (wv as f64 / rgrid[i as usize]) as f32;
                }
            }
            let mut view = ViewMut2 { data: &mut uvw, rs: 3, cs: 1, n: nrow };
            // empty cells give 0/0 = NaN for zero weights; make the grid non-zero like Briggs does
            for x in grid.iter_mut() {
                *x += 1.0;
            }
            for x in rgrid.iter_mut() {
                *x += 1.0;
            }
            let mut rw2 = w.clone();
            for r in 0..nrow {
                for c in 0..nch {
                    let wv = rw2[r * nch + c];
                    let mut i = if wv == 0.0 { 0 } else { ref_index(ruv[r * 3], ruv[r * 3 + 1], freqs[c], CELL, xymax, npixx, if off { offs[c] } else { 0 }) as i64 };
                    if i >= grid.len() as i64 {
                        i = 0;
                    }
                    rw2[r * nch + c] = (wv as f64 / rgrid[i as usize]) as f32;
                }
            }
            divide_core(&grid, &mut view, &mut w, nch, &g).unwrap();
            let fb = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(fb(&w), fb(&rw2));
        }
    }

    #[test]
    fn an_index_outside_the_grid_is_refused_by_name_and_zero_weights_are_not() {
        let nch = 2;
        let freqs = vec![1.0e9, 1.1e9];
        let mut uvw = vec![1.0e6, 2.0e6, 0.0, 10.0, 20.0, 0.0];
        let g = Geom { freqs: &freqs, cell: CELL, xymax: 3, npixx: 7, chanoff: None };
        let mut grid = vec![0f64; 40];
        let mut view = ViewMut2 { data: &mut uvw, rs: 3, cs: 1, n: 2 };
        let e = accumulate_core(&mut grid, &mut view, &[1.0, 1.0, 1.0, 1.0], nch, &g).unwrap_err();
        assert!(e.starts_with("weight grid index ") && e.ends_with(" out of range"), "{}", e);
        // the same row with zero weights is fine and adds nothing
        let mut uvw2 = vec![1.0e6, 2.0e6, 0.0, 10.0, 20.0, 0.0];
        let mut view = ViewMut2 { data: &mut uvw2, rs: 3, cs: 1, n: 2 };
        let mut grid = vec![0f64; 40];
        accumulate_core(&mut grid, &mut view, &[0.0, -0.0, 1.0, 1.0], nch, &g).unwrap();
        assert_eq!(grid.iter().sum::<f64>(), 2.0);
    }

    #[test]
    fn wrong_lengths_are_refused() {
        let freqs = vec![1.0e9];
        let mut uvw = vec![0f64; 3];
        let g = Geom { freqs: &freqs, cell: CELL, xymax: 3, npixx: 7, chanoff: None };
        let mut view = ViewMut2 { data: &mut uvw, rs: 3, cs: 1, n: 1 };
        assert!(accumulate_core(&mut vec![0f64; 28], &mut view, &[1.0, 1.0], 1, &g).is_err());
        let mut w = [1.0f32, 1.0];
        assert!(divide_core(&[1.0; 28], &mut view, &mut w, 1, &g).is_err());
    }
}
