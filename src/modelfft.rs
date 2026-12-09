//! The degrid build's per-facet model cut and FFT (DDFacet#153 item 3), as one call with
//! the GIL released.
//!
//! The Python path is `ClassImToGrid.GiveModelTessel` (`ToGrid=False, ApplyNorm=True`)
//! followed by `ClassDDEGridMachine.model_grid_fft`: a float32 cut, normalise, weight, a
//! `SumFlux` over the positive pixels, Sphe divide, Sphe threshold, a transpose-flip, a
//! scale, then (unless the cube is all zero) a complex64 cast, per-plane `ifftshift`, the
//! forward FFT (`fft::SerialPlanes`, the same plan and per-plane arithmetic as
//! `pyFFT2Batch(nthreads=1)`), per-plane `fftshift`, a complex division by `N*N`, and a
//! `complex64` copy.  That is about six passes over a cube of padded facet planes; here
//! every plane is built, transformed and written out once.
//!
//! The result is **bit-identical** to the numpy path, which the callers rely on.  Each
//! numpy operation is one rounding in float32, and so is each operation here (Rust never
//! contracts `a * b + c`).  The order of operations per pixel of a selected plane:
//!
//! 1. cut: `plane[region] = image[ch, pol][region']` (a plane that is zero everywhere stops
//!    here: it is left as cut, not flipped, and adds nothing to `SumFlux`, as the `continue`
//!    in `GiveModelTessel` does);
//! 2. `x / norm` (float32 division);
//! 3. `x * sw`, where `sw` is the SW box value, or `0.0` outside the box (`x * 0.0` is
//!    computed, not skipped: it is `-0.0` for a negative `x`, and NaN for NaN or inf);
//! 4. the pixels `> 0` are collected, in C order, for the caller to sum with numpy's own
//!    pairwise `np.sum` (`SumFlux` stays in numpy);
//! 5. `x / sphe`; then every pixel with `sphe < 1e-3` is set to `+0.0` (the whole plane,
//!    not only the cut region);
//! 6. the transpose-flip, `new[r, c] = old[c, n - 1 - r]`;
//! 7. `x * scale` for every plane of the cube (the planes the channel set does not name
//!    are zero and stay so), `scale = float32((OverS * n)**2)` rounded once by the caller;
//! 8. if no pixel of the cube is non-zero the call reports so and the output is not
//!    meaningful (`model_grid_fft` returns `None` for such a facet);
//! 9. `re = x`, `im = +0.0`; `ifftshift` is an index shift, `out[i] = in[(i + n/2) % n]` on
//!    both axes; the FFT; `fftshift`, `out[i] = in[(i - n/2) mod n]`; then the division of
//!    each complex value by the complex scalar `(n*n, 0)`, written out exactly as numpy's
//!    complex division loop: `rat = 0 / d`, `scl = 1 / (d + 0 * rat)`, `re' = (re + im *
//!    rat) * scl`, `im' = (im - re * rat) * scl`.
//!
//! Single threaded: the caller is the degrid build thread and the rayon region is running
//! beside it.

use num_complex::Complex32;
use crate::fft::SerialPlanes;


/// The cut geometry and the arrays one call reads, all float32 and C-contiguous.
pub struct Cut<'a> {
    pub image: &'a [f32],
    pub nch: usize,
    pub npol: usize,
    /// side of the (square) model image
    pub npix: usize,
    /// the channels to fill, in the order `SumFlux` is accumulated; distinct, `< nch`
    pub chans: &'a [usize],
    /// the facet normalisation image, `npix x npix`
    pub norm: &'a [f32],
    /// padded facet side
    pub n1: usize,
    /// `n1 x n1`
    pub sphe: &'a [f32],
    /// the non-zero box of the spatial weight and its `[x0, x1, y0, y1]` in the `n1 x n1` plane
    pub sw_box: &'a [f32],
    pub sw_bounds: [usize; 4],
    /// `[x0d, x1d, y0d, y1d]`: the region of the model image
    pub src: [usize; 4],
    /// `[x0p, x1p, y0p, y1p]`: the region of the padded plane
    pub dst: [usize; 4],
    pub scale: f32,
}

pub fn validate(c: &Cut, out_len: usize) -> Result<(), String> {
    let n1 = c.n1;
    if n1 == 0 {
        return Err("pyModelCutFFT: padded facet side is zero".into());
    }
    if c.image.len() != c.nch * c.npol * c.npix * c.npix {
        return Err("pyModelCutFFT: image length does not match its shape".into());
    }
    if c.norm.len() != c.npix * c.npix {
        return Err(format!("pyModelCutFFT: norm has {} values, expected {}x{}", c.norm.len(), c.npix, c.npix));
    }
    if c.sphe.len() != n1 * n1 {
        return Err(format!("pyModelCutFFT: Sphe has {} values, expected {}x{}", c.sphe.len(), n1, n1));
    }
    if out_len != c.nch * c.npol * n1 * n1 {
        return Err(format!("pyModelCutFFT: out has {} values, expected {} planes of {}x{}", out_len, c.nch * c.npol, n1, n1));
    }
    let [sx0, sx1, sy0, sy1] = c.sw_bounds;
    if sx0 > sx1 || sx1 > n1 || sy0 > sy1 || sy1 > n1 || c.sw_box.len() != (sx1 - sx0) * (sy1 - sy0) {
        return Err("pyModelCutFFT: SW box does not fit its bounds".into());
    }
    let [x0d, x1d, y0d, y1d] = c.src;
    let [x0p, x1p, y0p, y1p] = c.dst;
    if x0d > x1d || y0d > y1d || x1d > c.npix || y1d > c.npix {
        return Err("pyModelCutFFT: source region outside the model image".into());
    }
    if x0p > x1p || y0p > y1p || x1p > n1 || y1p > n1 {
        return Err("pyModelCutFFT: destination region outside the padded facet".into());
    }
    if x1d - x0d != x1p - x0p || y1d - y0d != y1p - y0p {
        return Err("pyModelCutFFT: source and destination regions differ in size".into());
    }
    let mut seen = vec![false; c.nch];
    for &ch in c.chans {
        if ch >= c.nch {
            return Err(format!("pyModelCutFFT: channel {} out of range ({} channels)", ch, c.nch));
        }
        if seen[ch] {
            return Err(format!("pyModelCutFFT: channel {} listed twice", ch));
        }
        seen[ch] = true;
    }
    Ok(())
}

/// The pixels `> 0` of each processed plane (`None`: a plane that was zero everywhere).
pub type Positives = Vec<Option<Vec<f32>>>;

/// Returns `(any_nonzero, positives)`: `positives[k]` is `None` for a plane that was zero
/// everywhere, else the pixels `> 0` after the weight, in C order, one entry per
/// `(chans[i], pol)` in that order.
pub fn model_cut_fft_core(c: &Cut, out: &mut [Complex32]) -> Result<(bool, Positives), String> {
    validate(c, out.len())?;
    let n1 = c.n1;
    let npl = n1 * n1;
    let [x0d, _, y0d, _] = c.src;
    let [x0p, x1p, y0p, y1p] = c.dst;
    let [sx0, sx1, sy0, sy1] = c.sw_bounds;
    let (rows, cols) = (x1p - x0p, y1p - y0p);
    let half = n1 / 2;
    let divisor = (n1 * n1) as f32;
    // numpy's complex64 division by the complex scalar (divisor, 0)
    let rat = 0.0f32 / divisor;
    let scl = 1.0f32 / (divisor + 0.0f32 * rat);

    let mut selected = vec![usize::MAX; c.nch]; // position of the channel in `chans`
    for (k, &ch) in c.chans.iter().enumerate() {
        selected[ch] = k;
    }
    let mut positives: Vec<Option<Vec<f32>>> = vec![None; c.chans.len() * c.npol];
    let mut any = false;
    let mut fft = SerialPlanes::forward(n1)?;
    let mut work = vec![0f32; npl]; // the cut plane
    let mut flipped = vec![0f32; npl];
    let mut cplane = vec![Complex32::new(0.0, 0.0); npl];

    for ch in 0..c.nch {
        for pol in 0..c.npol {
            let fin: &[f32] = if selected[ch] == usize::MAX {
                // not a channel of the set: the plane is zero
                for v in work.iter_mut() {
                    *v = 0.0;
                }
                &work
            } else {
                for v in work.iter_mut() {
                    *v = 0.0;
                }
                let src = &c.image[(ch * c.npol + pol) * c.npix * c.npix..];
                for i in 0..rows {
                    let s = &src[(x0d + i) * c.npix + y0d..(x0d + i) * c.npix + y0d + cols];
                    work[(x0p + i) * n1 + y0p..(x0p + i) * n1 + y0p + cols].copy_from_slice(s);
                }
                if work.iter().all(|&v| v == 0.0) {
                    // left as cut: no normalise, no flip, no SumFlux
                    &work
                } else {
                    let mut pos = Vec::new();
                    for i in 0..rows {
                        let nrow = &c.norm[(x0d + i) * c.npix + y0d..(x0d + i) * c.npix + y0d + cols];
                        let wrow = &mut work[(x0p + i) * n1 + y0p..(x0p + i) * n1 + y0p + cols];
                        let x = x0p + i;
                        // two passes over the row so that the arithmetic vectorises: the
                        // weight, and then the scan for the pixels `> 0`
                        if x >= sx0 && x < sx1 {
                            let (ya, yb) = (sy0.max(y0p), sy1.min(y1p));
                            let brow = &c.sw_box[(x - sx0) * (sy1 - sy0)..(x - sx0 + 1) * (sy1 - sy0)];
                            for j in 0..cols {
                                let y = y0p + j;
                                let a = wrow[j] / nrow[j];
                                // `a * 0.0` outside the box is computed, not skipped
                                wrow[j] = if y >= ya && y < yb { a * brow[y - sy0] } else { a * 0.0f32 };
                            }
                        } else {
                            for j in 0..cols {
                                wrow[j] = (wrow[j] / nrow[j]) * 0.0f32;
                            }
                        }
                        pos.extend(wrow.iter().copied().filter(|&b| b > 0.0));
                    }
                    positives[selected[ch] * c.npol + pol] = Some(pos);
                    for i in 0..rows {
                        let srow = &c.sphe[(x0p + i) * n1 + y0p..(x0p + i) * n1 + y0p + cols];
                        let wrow = &mut work[(x0p + i) * n1 + y0p..(x0p + i) * n1 + y0p + cols];
                        for j in 0..cols {
                            wrow[j] /= srow[j];
                        }
                    }
                    // the Sphe threshold and the transpose-flip in one pass: `flipped[r, c] =
                    // work[c, n1 - 1 - r]`, which is `0` where `sphe[c, n1 - 1 - r] < 1e-3`.  The
                    // threshold sets `+0.0` in the plane before the flip, and the flip moves values
                    // without changing them, so reading through the mask is the same.  Tiled, as
                    // the read is down a column.
                    pub const T: usize = 32;
                    for r0 in (0..n1).step_by(T) {
                        for c0 in (0..n1).step_by(T) {
                            for r in r0..(r0 + T).min(n1) {
                                let col = n1 - 1 - r;
                                for cc in c0..(c0 + T).min(n1) {
                                    let k = cc * n1 + col;
                                    flipped[r * n1 + cc] = if c.sphe[k] < 1e-3f32 { 0.0 } else { work[k] };
                                }
                            }
                        }
                    }
                    &flipped
                }
            };
            // scale, the non-zero test, then cast + ifftshift in one pass:
            // `cplane[i, j] = fin[(i + h) % n, (j + h) % n] * scale`, a row at a time in two runs
            for i in 0..n1 {
                let srow = &fin[((i + half) % n1) * n1..((i + half) % n1 + 1) * n1];
                let drow = &mut cplane[i * n1..(i + 1) * n1];
                for (d, &sv) in drow[..n1 - half].iter_mut().zip(srow[half..].iter()) {
                    let v = sv * c.scale;
                    any |= v != 0.0;
                    *d = Complex32::new(v, 0.0);
                }
                for (d, &sv) in drow[n1 - half..].iter_mut().zip(srow[..half].iter()) {
                    let v = sv * c.scale;
                    any |= v != 0.0;
                    *d = Complex32::new(v, 0.0);
                }
            }
            fft.transform(&mut cplane);
            // fftshift + the complex division, straight into the output plane
            let oplane = &mut out[(ch * c.npol + pol) * npl..(ch * c.npol + pol + 1) * npl];
            // out[i, j] = cplane[(i - h) mod n, (j - h) mod n], a row at a time in two runs
            let fix = |v: Complex32| Complex32::new((v.re + v.im * rat) * scl, (v.im - v.re * rat) * scl);
            for i in 0..n1 {
                let si = (i + n1 - half) % n1;
                let srow = &cplane[si * n1..(si + 1) * n1];
                let drow = &mut oplane[i * n1..(i + 1) * n1];
                for (d, &v) in drow[..half].iter_mut().zip(srow[n1 - half..].iter()) {
                    *d = fix(v);
                }
                for (d, &v) in drow[half..].iter_mut().zip(srow[..n1 - half].iter()) {
                    *d = fix(v);
                }
            }
        }
    }
    Ok((any, positives))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft::fft2_batch_serial;

    pub fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((*seed >> 40) as f32) / (1u64 << 24) as f32) - 0.4
    }

    /// The Python path, one whole-array step at a time, with a full SW array and the stack
    /// FFT of `fft2_batch_serial`: what the fused loops must reproduce bit for bit.
    fn reference(c: &Cut) -> Out {
        let n1 = c.n1;
        let [x0d, _, y0d, _] = c.src;
        let [x0p, x1p, y0p, y1p] = c.dst;
        let mut sw = vec![0f32; n1 * n1];
        let [sx0, sx1, sy0, sy1] = c.sw_bounds;
        for x in sx0..sx1 {
            for y in sy0..sy1 {
                sw[x * n1 + y] = c.sw_box[(x - sx0) * (sy1 - sy0) + (y - sy0)];
            }
        }
        let mut cube = vec![0f32; c.nch * c.npol * n1 * n1];
        let mut pos = vec![None; c.chans.len() * c.npol];
        for (k, &ch) in c.chans.iter().enumerate() {
            for pol in 0..c.npol {
                let plane = &mut cube[(ch * c.npol + pol) * n1 * n1..(ch * c.npol + pol + 1) * n1 * n1];
                for x in x0p..x1p {
                    for y in y0p..y1p {
                        plane[x * n1 + y] = c.image[((ch * c.npol + pol) * c.npix + x0d + (x - x0p)) * c.npix + y0d + (y - y0p)];
                    }
                }
                if plane.iter().all(|&v| v == 0.0) {
                    continue;
                }
                for x in x0p..x1p {
                    for y in y0p..y1p {
                        plane[x * n1 + y] /= c.norm[(x0d + x - x0p) * c.npix + y0d + y - y0p];
                    }
                }
                for x in x0p..x1p {
                    for y in y0p..y1p {
                        plane[x * n1 + y] *= sw[x * n1 + y];
                    }
                }
                pos[k * c.npol + pol] = Some(plane.iter().copied().filter(|&v| v > 0.0).collect());
                for x in x0p..x1p {
                    for y in y0p..y1p {
                        plane[x * n1 + y] /= c.sphe[x * n1 + y];
                    }
                }
                for (i, p) in plane.iter_mut().enumerate().take(n1 * n1) {
                    if c.sphe[i] < 1e-3 {
                        *p = 0.0;
                    }
                }
                let old = plane.to_vec();
                for r in 0..n1 {
                    for cc in 0..n1 {
                        plane[r * n1 + cc] = old[cc * n1 + (n1 - 1 - r)];
                    }
                }
            }
        }
        for v in cube.iter_mut() {
            *v *= c.scale;
        }
        let any = cube.iter().any(|&v| v != 0.0);
        let h = n1 / 2;
        let mut stack = vec![Complex32::new(0.0, 0.0); cube.len()];
        for (p, plane) in cube.chunks(n1 * n1).enumerate() {
            // ifftshift as np.roll by -(n/2) on both axes
            for i in 0..n1 {
                for j in 0..n1 {
                    stack[p * n1 * n1 + ((i + n1 - h) % n1) * n1 + (j + n1 - h) % n1] = Complex32::new(plane[i * n1 + j], 0.0);
                }
            }
        }
        fft2_batch_serial(&mut stack, c.nch * c.npol, n1, false).unwrap();
        let mut out = stack.clone();
        let d = (n1 * n1) as f32;
        for p in 0..c.nch * c.npol {
            for i in 0..n1 {
                for j in 0..n1 {
                    // fftshift as np.roll by +(n/2)
                    let v = stack[p * n1 * n1 + ((i + n1 - h) % n1) * n1 + (j + n1 - h) % n1];
                    let rat = 0.0f32 / d;
                    let scl = 1.0f32 / (d + 0.0f32 * rat);
                    out[p * n1 * n1 + i * n1 + j] = Complex32::new((v.re + v.im * rat) * scl, (v.im - v.re * rat) * scl);
                }
            }
        }
        (any, out, pos)
    }

    struct Case {
        image: Vec<f32>,
        norm: Vec<f32>,
        sphe: Vec<f32>,
        sw_box: Vec<f32>,
    }

    fn case(nch: usize, npol: usize, npix: usize, n1: usize, seed: u64, zero_chan: Option<usize>) -> Case {
        let mut s = seed;
        let mut image: Vec<f32> = (0..nch * npol * npix * npix).map(|_| if lcg(&mut s) > 0.3 { lcg(&mut s) } else { 0.0 }).collect();
        if let Some(z) = zero_chan {
            for v in &mut image[z * npol * npix * npix..(z + 1) * npol * npix * npix] {
                *v = 0.0;
            }
        }
        let norm = (0..npix * npix).map(|_| 0.5 + lcg(&mut s).abs()).collect();
        // a Sphe with a masked rim, as the real one has
        let mut sphe: Vec<f32> = (0..n1 * n1).map(|_| 0.2 + lcg(&mut s).abs()).collect();
        for i in 0..n1 {
            sphe[i] = 1e-4;
            sphe[i * n1] = 5e-4;
        }
        let sw_box = (0..(n1 - 4) * (n1 - 6)).map(|_| lcg(&mut s).abs()).collect();
        Case { image, norm, sphe, sw_box }
    }

    type Out = (bool, Vec<Complex32>, Positives);

    #[allow(clippy::too_many_arguments)]
    fn run(cs: &Case, nch: usize, npol: usize, npix: usize, n1: usize, chans: &[usize], src: [usize; 4], dst: [usize; 4]) -> (Out, Out) {
        let c = Cut {
            image: &cs.image, nch, npol, npix, chans, norm: &cs.norm, n1, sphe: &cs.sphe,
            sw_box: &cs.sw_box, sw_bounds: [2, n1 - 2, 1, n1 - 5], src, dst, scale: ((11 * n1) * (11 * n1)) as f32,
        };
        let mut out = vec![Complex32::new(7.0, 7.0); nch * npol * n1 * n1];
        let (any, pos) = model_cut_fft_core(&c, &mut out).unwrap();
        let r = reference(&c);
        ((any, out, pos), r)
    }

    fn same(a: &Out, b: &Out) {
        assert_eq!(a.0, b.0);
        assert_eq!(a.2, b.2);
        if a.0 {
            for (x, y) in a.1.iter().zip(b.1.iter()) {
                assert_eq!((x.re.to_bits(), x.im.to_bits()), (y.re.to_bits(), y.im.to_bits()));
            }
        }
    }

    #[test]
    fn fused_equals_the_stepwise_path_whole_cut_odd_and_even_sizes() {
        for &(n1, npix) in &[(9usize, 20usize), (15, 31), (16, 40)] {
            let cs = case(3, 1, npix, n1, 11, None);
            let (a, b) = run(&cs, 3, 1, npix, n1, &[0, 1, 2], [3, 3 + n1, 4, 4 + n1], [0, n1, 0, n1]);
            same(&a, &b);
        }
    }

    #[test]
    fn fused_equals_the_stepwise_path_clipped_cut_unselected_and_zero_planes() {
        let (n1, npix) = (13usize, 30usize);
        let cs = case(4, 2, npix, n1, 5, Some(2));
        // the facet hangs off the image: a partial region of the padded plane
        let (a, b) = run(&cs, 4, 2, npix, n1, &[3, 2, 0], [0, 9, 21, 30], [4, 13, 0, 9]);
        same(&a, &b);
        assert!(a.2[2].is_none() && a.2[0].is_some());
    }

    #[test]
    fn an_all_zero_cube_is_reported() {
        let (n1, npix) = (9usize, 20usize);
        let mut cs = case(2, 1, npix, n1, 3, None);
        cs.image.iter_mut().for_each(|v| *v = 0.0);
        let (a, b) = run(&cs, 2, 1, npix, n1, &[0, 1], [0, n1, 0, n1], [0, n1, 0, n1]);
        assert!(!a.0 && !b.0);
    }

    #[test]
    fn bad_arguments_are_refused() {
        let (n1, npix) = (9usize, 20usize);
        let cs = case(2, 1, npix, n1, 3, None);
        let base = |chans: &'static [usize], src: [usize; 4], dst: [usize; 4]| {
            let c = Cut { image: &cs.image, nch: 2, npol: 1, npix, chans, norm: &cs.norm, n1, sphe: &cs.sphe,
                          sw_box: &cs.sw_box, sw_bounds: [2, n1 - 2, 1, n1 - 5], src, dst, scale: 2.0 };
            let mut out = vec![Complex32::new(0.0, 0.0); 2 * n1 * n1];
            model_cut_fft_core(&c, &mut out).map(|_| ())
        };
        assert!(base(&[0, 1], [0, 9, 0, 9], [0, 9, 0, 9]).is_ok());
        assert!(base(&[2], [0, 9, 0, 9], [0, 9, 0, 9]).is_err(), "channel out of range");
        assert!(base(&[1, 1], [0, 9, 0, 9], [0, 9, 0, 9]).is_err(), "duplicate channel");
        assert!(base(&[0], [15, 24, 0, 9], [0, 9, 0, 9]).is_err(), "source outside the image");
        assert!(base(&[0], [0, 9, 0, 9], [0, 10, 0, 9]).is_err(), "destination outside the facet");
        assert!(base(&[0], [0, 9, 0, 9], [0, 9, 0, 8]).is_err(), "region sizes differ");
        // a wrong output length
        let c = Cut { image: &cs.image, nch: 2, npol: 1, npix, chans: &[0], norm: &cs.norm, n1, sphe: &cs.sphe,
                      sw_box: &cs.sw_box, sw_bounds: [2, n1 - 2, 1, n1 - 5], src: [0, 9, 0, 9], dst: [0, 9, 0, 9], scale: 2.0 };
        let mut short = vec![Complex32::new(0.0, 0.0); n1 * n1];
        assert!(model_cut_fft_core(&c, &mut short).is_err());
        // SW box that does not fit its bounds
        let c2 = Cut { sw_bounds: [2, n1 - 2, 1, n1 - 4], ..c };
        let mut out = vec![Complex32::new(0.0, 0.0); 2 * n1 * n1];
        assert!(model_cut_fft_core(&c2, &mut out).is_err());
    }
}
