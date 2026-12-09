//! The W-term convolution functions, GIL-free (DDFacet#81, fix 4).
//!
//! `ModCF.ClassWTermModified` builds, for each facet, the anti-aliasing spheroidal and the
//! `Nw` W-kernels (and their conjugates).  In Python that is ~30 s of numpy and scipy FFTs per
//! corrected-imaging step, on a thread pool, all holding the GIL.  This module is the same
//! arithmetic in one call that runs inside `py.detach`:
//!
//! | here                       | `ModCF.py` / `ModTaper.py`                              |
//! |----------------------------|---------------------------------------------------------|
//! | [`Fft2::fft2c`]            | `fft2` / `ifft2` (`Fs(F2(iFs(A)))/size`, `Fs(iF2(iFs(A)))*size`) |
//! | [`sphe2d`], [`eval_sphe`]  | `ModTaper.Sphe2D`, `EvalSphe`                           |
//! | [`SpheMachine`]            | `SpheMachine.setSmall_fCF` / `MakeSphe`                 |
//! | [`compute_cf`]             | `ClassWTermModified.InitSphe` + `InitW`                 |
//! | [`polyval2d`]              | `ModFitPoly2D.polyval2d`                                |
//!
//! What stays in Python: `Give_dn`, i.e. `polyfit2d` (the 36-coefficient least-squares fit of
//! the sphere's `n-1` around the facet centre).  numpy's `lstsq(rcond=-1)` is a truncated-SVD
//! solve on a matrix whose condition number is ~1e20 (monomials of a ~1e-2 radius up to the
//! tenth power), so the coefficients it returns, and the `Cu`/`Cv` taken from them, are
//! SVD-truncation specific.  They are computed there once per facet (LAPACK and the ufuncs
//! release the GIL) and passed in, so `Cu`, `Cv` and the polynomial are bit-identical.
//!
//! Everything is `f64` / `Complex64` internally, and cast to `f32` / `Complex32` where Python
//! does (`np.complex64(fzW)`, `dS(...)`).  Single-threaded: the facet thread pool supplies the
//! parallelism.  The result is a pure function of the inputs.
//!
//! The one place the arithmetic is not the same sequence of operations: the support estimate
//! needs only the middle row of a 501 x 501 FFT, which is the 1-D FFT of the column sums, and
//! the conjugate W-plane is read off the plane by the transform's Hermitian symmetry instead
//! of being transformed again (see [`conj_plane`]).  Both agree to rounding.


use num_complex::{Complex32, Complex64};
use rustfft::{Fft, FftPlanner};
use std::f64::consts::PI;
use std::sync::Arc;


pub type C64 = Complex64;

pub const ZERO: C64 = Complex64::new(0.0, 0.0);
/// `ClassWTermModified.InitSphe` -> `SpheMachine(Support=Sup)` default `SupportSpheCalc`.
pub const SUPPORT_SPHE_CALC: usize = 111;
/// `InitW`'s `SupMax = 501`: the grid on which the W-kernel's support is estimated.
pub const SUP_MAX_GRID: usize = 501;

/// 2-D FFTs on `f64` with the plans cached by length.
pub struct Fft2 {
    planner: FftPlanner<f64>,
}

impl Default for Fft2 {
    fn default() -> Self {
        Self::new()
    }
}

impl Fft2 {
    pub fn new() -> Fft2 {
        Fft2 {
            planner: FftPlanner::new(),
        }
    }

    pub fn plan(&mut self, n: usize, inverse: bool) -> Arc<dyn Fft<f64>> {
        if inverse {
            self.planner.plan_fft_inverse(n)
        } else {
            self.planner.plan_fft_forward(n)
        }
    }

    /// `Fs(F(iFs(a))) * scale` for a square `n x n` row-major `a`, `F` the unnormalised forward
    /// (`inverse == false`) or backward DFT, `Fs`/`iFs` numpy's `fftshift`/`ifftshift` (origin at
    /// `n / 2`, also for odd and even `n`).  `ModCF.fft2` is `scale = 1/n^2` forward,
    /// `ModCF.ifft2` is `scale = 1` backward.  All-zero rows are not transformed (their transform
    /// is zero), which makes the transform of a zero-padded array cost its non-zero rows only.
    pub fn fft2c(&mut self, a: &[C64], n: usize, inverse: bool, scale: f64) -> Vec<C64> {
        assert_eq!(a.len(), n * n);
        let fft = self.plan(n, inverse);
        let mut scratch = vec![ZERO; fft.get_inplace_scratch_len()];
        let h = n / 2;
        // b = iFs(a): b[i][j] = a[(i+h)%n][(j+h)%n]
        let mut b = vec![ZERO; n * n];
        for i in 0..n {
            let src = &a[((i + h) % n) * n..((i + h) % n + 1) * n];
            let dst = &mut b[i * n..(i + 1) * n];
            dst[..n - h].copy_from_slice(&src[h..]);
            dst[n - h..].copy_from_slice(&src[..h]);
        }
        for row in b.chunks_exact_mut(n) {
            if row.iter().any(|v| v.re != 0.0 || v.im != 0.0) {
                fft.process_with_scratch(row, &mut scratch);
            }
        }
        // columns: transpose, transform the rows, and write back through the shift
        let mut t = vec![ZERO; n * n];
        transpose(&b, &mut t, n);
        for row in t.chunks_exact_mut(n) {
            fft.process_with_scratch(row, &mut scratch);
        }
        // t[k][l] is the result at (l, k); Fs: out[(l+h)%n][(k+h)%n]
        let mut out = vec![ZERO; n * n];
        const B: usize = 32;
        for k0 in (0..n).step_by(B) {
            for l0 in (0..n).step_by(B) {
                for k in k0..(k0 + B).min(n) {
                    for l in l0..(l0 + B).min(n) {
                        out[((l + h) % n) * n + (k + h) % n] = t[k * n + l] * scale;
                    }
                }
            }
        }
        out
    }
}

pub fn transpose(src: &[C64], dst: &mut [C64], n: usize) {
    const B: usize = 32;
    for i0 in (0..n).step_by(B) {
        for j0 in (0..n).step_by(B) {
            for i in i0..(i0 + B).min(n) {
                for j in j0..(j0 + B).min(n) {
                    dst[j * n + i] = src[i * n + j];
                }
            }
        }
    }
}

/// `np.mgrid[start:stop:n*1j]` along one axis: `i * step + start`, `step = (stop-start)/(n-1)`.
pub fn mgrid_axis(start: f64, stop: f64, n: usize) -> Vec<f64> {
    let step = if n > 1 {
        (stop - start) / ((n - 1) as f64)
    } else {
        1.0
    };
    (0..n).map(|i| (i as f64) * step + start).collect()
}

/// `np.linspace(start, stop, num)` (endpoint included), as numpy computes it.
pub fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    let delta = stop - start;
    let mut y: Vec<f64> = (0..num).map(|i| i as f64).collect();
    if num > 1 {
        let step = delta / ((num - 1) as f64);
        if step == 0.0 {
            y.iter_mut().for_each(|v| *v = (*v / ((num - 1) as f64)) * delta);
        } else {
            y.iter_mut().for_each(|v| *v *= step);
        }
    } else {
        y.iter_mut().for_each(|v| *v *= delta);
    }
    y.iter_mut().for_each(|v| *v += start);
    if num > 1 {
        y[num - 1] = stop;
    }
    y
}

/// `ModTaper.EvalSphe`.
pub fn eval_sphe(nu: f64) -> f64 {
    pub const P: [[f64; 5]; 2] = [
        [8.203343e-2, -3.644705e-1, 6.278660e-1, -5.335581e-1, 2.312756e-1],
        [4.028559e-3, -3.697768e-2, 1.021332e-1, -1.201436e-1, 6.412774e-2],
    ];
    const Q: [[f64; 3]; 2] = [
        [1.0, 8.212018e-1, 2.078043e-1],
        [1.0, 9.599102e-1, 2.918724e-1],
    ];
    let (part, end) = if (0.0..0.75).contains(&nu) {
        (0, 0.75)
    } else if (0.75..=1.0).contains(&nu) {
        (1, 1.0)
    } else {
        return 0.0;
    };
    let nusq = nu * nu;
    let delnusq = nusq - end * end;
    let mut pow = delnusq;
    let mut top = P[part][0];
    for c in &P[part][1..] {
        top += c * pow;
        pow *= delnusq;
    }
    let mut pow = delnusq;
    let mut bot = Q[part][0];
    for c in &Q[part][1..] {
        bot += c * pow;
        pow *= delnusq;
    }
    (1.0 - nusq) * (top / bot)
}

/// `ModTaper.Sphe2D(npix)`.
pub fn sphe2d(npix: usize) -> Vec<f64> {
    let x = mgrid_axis(-1.0, 1.0, npix);
    let mut z = Vec::with_capacity(npix * npix);
    for xi in &x {
        for yj in &x {
            z.push(eval_sphe((xi * xi + yj * yj).sqrt().abs()));
        }
    }
    z
}

/// `ModCF.ZeroPad`: `a` (`na x na`) into the middle of an `n x n` zero array, offset
/// `(n-na)//2`, plus one when `n` is even.
pub fn zero_pad(a: &[C64], na: usize, n: usize) -> Result<Vec<C64>, String> {
    let off = (n.wrapping_sub(na)) / 2 + usize::from(n.is_multiple_of(2));
    if n < na || off + na > n {
        return Err(format!("cannot zero-pad {na}x{na} into {n}x{n}"));
    }
    let mut b = vec![ZERO; n * n];
    for i in 0..na {
        b[(off + i) * n + off..(off + i) * n + off + na].copy_from_slice(&a[i * na..(i + 1) * na]);
    }
    Ok(b)
}

/// `ModCF.SpheMachine(Support=sup)` (`Type="Sphe"`): the `Small_fCF` and `MakeSphe`.
pub struct SpheMachine {
    small: Vec<C64>,
    na: usize,
}

impl SpheMachine {
    pub fn new(fft: &mut Fft2, support: usize) -> SpheMachine {
        let ns = SUPPORT_SPHE_CALC;
        let cf: Vec<C64> = sphe2d(ns).into_iter().map(|v| C64::new(v, 0.0)).collect();
        let fcf = fft.fft2c(&cf, ns, false, 1.0 / ((ns * ns) as f64));
        let xc = ns / 2;
        let (lo, hi) = (xc - support / 2, xc + support / 2 + 1);
        let na = hi - lo;
        let mut small = Vec::with_capacity(na * na);
        for i in lo..hi {
            small.extend_from_slice(&fcf[i * ns + lo..i * ns + hi]);
        }
        SpheMachine { small, na }
    }

    /// `MakeSphe(n)[2]`: `ifzfCF`, with `ifzfCF[ifzfCF < 0] = 1e-10` (numpy's complex order:
    /// lexicographic, real part first).
    pub fn make_sphe(&self, fft: &mut Fft2, n: usize) -> Result<Vec<C64>, String> {
        let zf = zero_pad(&self.small, self.na, n)?;
        let mut out = fft.fft2c(&zf, n, true, 1.0);
        for v in out.iter_mut() {
            if v.re < 0.0 || (v.re == 0.0 && v.im < 0.0) {
                *v = C64::new(1e-10, 0.0);
            }
        }
        Ok(out)
    }
}

/// `ModFitPoly2D.polyval2d(x, y, m)` over a separable grid `x_i, y_j` (the `mgrid` of
/// `InitW`): `sum_k m[k] x^i y^j`, `k = i * (order+1) + j`, accumulated in `k` order.
pub fn polyval2d(xs: &[f64], ys: &[f64], m: &[f64]) -> Vec<f64> {
    let order = (m.len() as f64).sqrt() as usize - 1;
    let pw = |v: &[f64]| -> Vec<Vec<f64>> {
        (0..=order)
            .map(|p| v.iter().map(|&t| t.powi(p as i32)).collect())
            .collect()
    };
    let (px, py) = (pw(xs), pw(ys));
    let mut z = vec![0.0; xs.len() * ys.len()];
    for (ix, row) in z.chunks_exact_mut(ys.len()).enumerate() {
        for (jy, v) in row.iter_mut().enumerate() {
            for i in 0..=order {
                for j in 0..=order {
                    *v += m[i * (order + 1) + j] * px[i][ix] * py[j][jy];
                }
            }
        }
    }
    z
}

/// The conjugate plane's transform from the plane's: with `A' = conj(A)`,
/// `fft2(A')[k] = conj(fft2(A)[(2h - k) mod n])` in each axis, `h = n/2` (the shifted
/// transform's origin).  Exact for the transform; only the rounding differs from a second FFT.
pub fn conj_plane(fz: &[C64], n: usize) -> Vec<C64> {
    let h = n / 2;
    let mut out = vec![ZERO; n * n];
    for k1 in 0..n {
        let s1 = (2 * h + n - k1) % n;
        for k2 in 0..n {
            out[k1 * n + k2] = fz[s1 * n + (2 * h + n - k2) % n].conj();
        }
    }
    out
}

/// `GiveReorgCF` of `A.astype(complex64)`: flat `[i, j, a, b] = A[i + a*over, j + b*over]`
/// (the caller reshapes to `(n, n)`, as Python's `reshape` does).
pub fn reorg_cf(a: &[C64], n: usize, over: usize) -> Vec<Complex32> {
    let sup = n / over;
    let mut out = Vec::with_capacity(n * n);
    for i in 0..over {
        for j in 0..over {
            for p in 0..sup {
                for q in 0..sup {
                    let v = a[(i + p * over) * n + j + q * over];
                    out.push(Complex32::new(v.re as f32, v.im as f32));
                }
            }
        }
    }
    out
}

/// What `ClassWTermModified.__init__` stores in `cf_dict` / on itself, apart from `Cu`, `Cv`.
pub struct CfOut {
    pub sphe: Vec<f64>,
    pub inv_sphe: Vec<f32>,
    pub sups: Vec<i64>,
    pub w: Vec<f64>,
    /// `Wplanes` then `WplanesConj`: `(side, data)`.
    pub planes: Vec<(usize, Vec<Complex32>)>,
}

pub struct CfParams {
    pub cell: f64,
    pub sup: i64,
    pub nw: usize,
    pub wmax: f64,
    pub npix: usize,
    pub wave_min: f64,
    pub over_s: usize,
}

/// `np.interp(x, xp, fp)` for ascending `xp` (as `interp1d` delegates for linear, 1-D).
pub fn np_interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    if x > xp[n - 1] {
        return fp[n - 1];
    }
    // last j with xp[j] <= x
    let j = xp.partition_point(|&v| v <= x).saturating_sub(1);
    if j >= n - 1 || xp[j] == x {
        return fp[j];
    }
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    slope * (x - xp[j]) + fp[j]
}

/// The `SupMax` of `InitW`: `None` where Python's `try` raises (and `SupMax = Sup` is used).
pub fn estimate_sup_max(
    fft: &mut Fft2,
    spheres: &SpheMachine,
    p: &CfParams,
    lrad: f64,
) -> Result<Option<i64>, String> {
    let n = SUP_MAX_GRID;
    let sphe_w = spheres.make_sphe(fft, n)?;
    let a = lrad * 2f64.sqrt();
    let lm = mgrid_axis(-a, a, n);
    let wl = p.wmax / p.wave_min;
    // middle row of fft2(W) = 1-D FFT of the column sums of iFs(W) (see the module docs)
    let h = n / 2;
    let mut colsum = vec![ZERO; n];
    for (i, l) in lm.iter().enumerate() {
        for (j, m) in lm.iter().enumerate() {
            let n_1 = (1. - l * l - m * m).sqrt() - 1.;
            let ph = ((-2.0 * PI) * wl) * n_1;
            let w = C64::new(ph.cos(), ph.sin()) * sphe_w[i * n + j];
            colsum[(j + n - h) % n] += w; // iFs: b[.][c] = W[.][(c+h)%n]
        }
    }
    let plan = fft.plan(n, false);
    plan.process(&mut colsum);
    let norm = (n * n) as f64;
    // fW[(n-1)//2, j] = F[0, (j - h) mod n] / n^2
    let row: Vec<f64> = (0..n).map(|j| (colsum[(j + n - h) % n] / norm).norm()).collect();
    let mx = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let fw1d: Vec<f64> = row[(n - 1) / 2..].iter().map(|v| v / mx).collect();
    if fw1d.iter().any(|v| !v.is_finite()) {
        return Ok(None);
    }
    let mut ind: Vec<usize> = (0..fw1d.len()).collect();
    ind.sort_by(|&a, &b| fw1d[a].partial_cmp(&fw1d[b]).unwrap());
    let xs: Vec<f64> = ind.iter().map(|&i| fw1d[i]).collect();
    let ys: Vec<f64> = ind.iter().map(|&i| i as f64).collect();
    let target = 1. / 1000.;
    if target < xs[0] || target > xs[xs.len() - 1] {
        return Ok(None); // interp1d: "A value in x_new is below/above the interpolation range"
    }
    Ok(Some(np_interp(target, &xs, &ys) as i64))
}

/// `InitSphe` + `InitW` with the polynomial `coef` (`Give_dn`'s `CoefPoly`) given.
pub fn compute_cf(p: &CfParams, coef: &[f64]) -> Result<CfOut, String> {
    let mut fft = Fft2::new();
    let over = p.over_s;
    let sup = p.sup;
    if sup < 1 || over < 1 || p.nw < 1 {
        return Err("Sup, OverS and Nw must be >= 1".into());
    }
    let spheres = SpheMachine::new(&mut fft, sup as usize);
    let ifz = spheres.make_sphe(&mut fft, p.npix)?;
    let sphe: Vec<f64> = ifz.iter().map(|v| v.re).collect();
    let inv_sphe: Vec<f32> = sphe.iter().map(|&v| (1. / v) as f32).collect();

    let radius_deg = ((p.npix as f64) / 2.) * p.cell / 3600.;
    let lrad = radius_deg * PI / 180.;

    // Nw = 1 gives Sups = [Sup] whatever SupMax is, so the estimate is not needed
    let sup_max = if p.nw > 1 {
        estimate_sup_max(&mut fft, &spheres, p, lrad)?.unwrap_or(sup)
    } else {
        sup
    };
    let hi = sup_max.max(sup);
    let mut sups: Vec<i64> = linspace(sup as f64, hi as f64, p.nw)
        .into_iter()
        .map(|v| v as i64)
        .collect();
    let w = linspace(0., p.wmax, p.nw);

    let mut planes = Vec::with_capacity(2 * p.nw);
    let mut conj_planes = Vec::with_capacity(p.nw);
    for i in 0..p.nw {
        if sups[i] % 2 == 0 {
            sups[i] += 1;
        }
        let s = sups[i] as usize;
        let this_sphe = spheres.make_sphe(&mut fft, s)?;
        let mut wk: Vec<C64> = this_sphe.iter().map(|v| C64::new(v.norm(), 0.0)).collect();
        if p.nw > 1 {
            let wl = w[i] / p.wave_min;
            let dx = 2. * lrad / (s as f64);
            let g = mgrid_axis(-lrad + dx / 2., lrad - dx / 2., s);
            let n_1 = polyval2d(&g, &g, coef);
            for (v, n1) in wk.iter_mut().zip(&n_1) {
                let ph = ((-2.0 * PI) * wl) * n1;
                *v = C64::new(ph.cos(), ph.sin()) * v.re;
            }
        }
        let n = s * over;
        let zw = zero_pad(&wk, s, n)?;
        let fzw = fft.fft2c(&zw, n, false, 1.0 / ((n * n) as f64));
        let fzwc = conj_plane(&fzw, n);
        planes.push((n, reorg_cf(&fzw, n, over)));
        conj_planes.push((n, reorg_cf(&fzwc, n, over)));
    }
    planes.extend(conj_planes);
    Ok(CfOut {
        sphe,
        inv_sphe,
        sups,
        w,
        planes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random values (splitmix64), so no rng crate is needed.
    pub fn noise(seed: u64, count: usize) -> Vec<f64> {
        let mut s = seed;
        (0..count)
            .map(|_| {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                (z >> 11) as f64 / (1u64 << 53) as f64 * 2. - 1.
            })
            .collect()
    }

    fn rand_c(seed: u64, n: usize) -> Vec<C64> {
        let v = noise(seed, 2 * n * n);
        (0..n * n).map(|i| C64::new(v[2 * i], v[2 * i + 1])).collect()
    }

    /// The definition: `out[k] = scale * sum_n a[n] exp(-+2 pi i (k-h)(n-h)/N)` per axis, `h = N//2`.
    fn naive(a: &[C64], n: usize, inverse: bool, scale: f64) -> Vec<C64> {
        let h = (n / 2) as f64;
        let sgn = if inverse { 1.0 } else { -1.0 };
        let mut out = vec![ZERO; n * n];
        for k1 in 0..n {
            for k2 in 0..n {
                let mut s = ZERO;
                for n1 in 0..n {
                    for n2 in 0..n {
                        let ph = sgn * 2. * PI
                            * ((k1 as f64 - h) * (n1 as f64 - h) + (k2 as f64 - h) * (n2 as f64 - h))
                            / n as f64;
                        s += a[n1 * n + n2] * C64::new(ph.cos(), ph.sin());
                    }
                }
                out[k1 * n + k2] = s * scale;
            }
        }
        out
    }

    fn maxdiff(a: &[C64], b: &[C64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| (x - y).norm()).fold(0., f64::max)
    }

    #[test]
    fn shifted_fft_matches_the_definition_odd_and_even() {
        let mut f = Fft2::new();
        for n in [5usize, 6, 7, 8] {
            let a = rand_c(n as u64, n);
            let nn = (n * n) as f64;
            assert!(maxdiff(&f.fft2c(&a, n, false, 1. / nn), &naive(&a, n, false, 1. / nn)) < 1e-12, "fwd n={n}");
            assert!(maxdiff(&f.fft2c(&a, n, true, 1.), &naive(&a, n, true, 1.)) < 1e-12, "inv n={n}");
        }
    }

    /// A delta at the shifted origin (index n/2) transforms to a constant 1/n^2 (forward, as
    /// `ModCF.fft2`), and a constant to n^2 * delta at the origin; this pins the normalisation
    /// that a round trip would hide.
    #[test]
    fn fft2_normalisation_and_origin() {
        let mut f = Fft2::new();
        for n in [9usize, 10] {
            let h = n / 2;
            let mut d = vec![ZERO; n * n];
            d[h * n + h] = C64::new(1., 0.);
            let fd = f.fft2c(&d, n, false, 1. / (n * n) as f64);
            assert!(fd.iter().all(|v| (v - C64::new(1. / (n * n) as f64, 0.)).norm() < 1e-15));
            let ones = vec![C64::new(1., 0.); n * n];
            let g = f.fft2c(&ones, n, true, 1.);
            for (i, v) in g.iter().enumerate() {
                let want = if i == h * n + h { (n * n) as f64 } else { 0. };
                assert!((v - C64::new(want, 0.)).norm() < 1e-12);
            }
        }
    }

    #[test]
    fn zero_rows_are_skipped_without_changing_the_result() {
        let mut f = Fft2::new();
        let (na, n) = (5, 15);
        let a = rand_c(3, na);
        let z = zero_pad(&a, na, n).unwrap();
        let fast = f.fft2c(&z, n, true, 1.);
        assert!(maxdiff(&fast, &naive(&z, n, true, 1.)) < 1e-11);
    }

    #[test]
    fn conjugate_plane_is_the_conjugate_symmetry_of_the_plane() {
        let mut f = Fft2::new();
        for n in [9usize, 10, 33] {
            let a = rand_c(7, n);
            let nn = 1. / (n * n) as f64;
            let ac: Vec<C64> = a.iter().map(|v| v.conj()).collect();
            let direct = f.fft2c(&ac, n, false, nn);
            let viasym = conj_plane(&f.fft2c(&a, n, false, nn), n);
            assert!(maxdiff(&direct, &viasym) < 1e-14, "n={n}");
        }
    }

    #[test]
    fn zero_pad_offsets_match_modcf() {
        // odd: (n - na)//2 ; even: +1
        let a = vec![C64::new(1., 0.); 9];
        let z = zero_pad(&a, 3, 7).unwrap();
        assert_eq!(z[2 * 7 + 2].re, 1.);
        assert_eq!(z[7 + 2].re, 0.);
        let z = zero_pad(&a, 3, 8).unwrap();
        assert_eq!(z[3 * 8 + 3].re, 1.);
        assert_eq!(z[2 * 8 + 3].re, 0.);
        assert!(zero_pad(&a, 3, 2).is_err());
    }

    /// `polyval2d`'s coefficient order: `m[i*(order+1)+j]` multiplies `x^i y^j`.
    #[test]
    fn polyval2d_coefficient_order() {
        let order = 5;
        let (xs, ys) = (vec![0.3, -0.7, 1.1], vec![0.5, 0.2]);
        for (i, j) in [(0usize, 0usize), (1, 0), (0, 1), (2, 3), (5, 5), (3, 2)] {
            let mut m = vec![0.0; (order + 1) * (order + 1)];
            m[i * (order + 1) + j] = 2.5;
            let z = polyval2d(&xs, &ys, &m);
            for (a, x) in xs.iter().enumerate() {
                for (b, y) in ys.iter().enumerate() {
                    let want = 2.5 * x.powi(i as i32) * y.powi(j as i32);
                    assert!((z[a * ys.len() + b] - want).abs() < 1e-13);
                }
            }
        }
    }

    #[test]
    fn linspace_interp_and_sphe_values() {
        assert_eq!(linspace(7., 31., 1), vec![7.]);
        assert_eq!(linspace(0., 1., 5), vec![0., 0.25, 0.5, 0.75, 1.]);
        assert_eq!(linspace(3., 3., 4), vec![3.; 4]);
        let g = mgrid_axis(-1., 1., 5);
        assert_eq!(g, vec![-1., -0.5, 0., 0.5, 1.]);
        assert!((np_interp(0.25, &[0., 1.], &[10., 20.]) - 12.5).abs() < 1e-15);
        assert_eq!(np_interp(0., &[0., 1.], &[10., 20.]), 10.);
        // EvalSphe: 0 outside [0, 1], continuous at 0.75, (1 - nu^2) * top/bot at 0
        assert_eq!(eval_sphe(1.01), 0.0);
        assert!((eval_sphe(0.75 - 1e-9) - eval_sphe(0.75)).abs() < 1e-6);
    }

    #[test]
    fn reorg_matches_the_numpy_slicing() {
        let (sup, over) = (3usize, 2usize);
        let n = sup * over;
        let a: Vec<C64> = (0..n * n).map(|i| C64::new(i as f64, 0.)).collect();
        let r = reorg_cf(&a, n, over);
        // B[i,j,p,q] = A[i::over, j::over][p, q], flat in (i, j, p, q)
        assert_eq!(r[0].re, 0.); // i=0,j=0,p=0,q=0
        assert_eq!(r[1].re, 2.); // q=1 -> column 0 + 1*over
        assert_eq!(r[3].re, (2 * n) as f32); // p=1 -> row 1*over
        assert_eq!(r[sup * sup].re, 1.); // j=1
        assert_eq!(r[over * sup * sup].re, n as f32); // i=1
    }

    #[test]
    fn compute_cf_small_is_finite_and_shaped() {
        // Nw = 1: a real, positive plane of side Sup*OverS; Nw = 3: planes grow with w
        let p = CfParams { cell: 20., sup: 7, nw: 1, wmax: 100., npix: 31, wave_min: 0.2, over_s: 5 };
        let out = compute_cf(&p, &[0.0; 36]).unwrap();
        assert_eq!(out.sups, vec![7]);
        assert_eq!(out.planes.len(), 2);
        assert_eq!(out.planes[0].0, 35);
        assert_eq!(out.sphe.len(), 31 * 31);
        assert!(out.sphe.iter().all(|v| *v > 0.));
        let p = CfParams { nw: 3, wmax: 2000., ..p };
        let out = compute_cf(&p, &[0.0; 36]).unwrap();
        assert_eq!(out.planes.len(), 6);
        assert!(out.sups[0] == 7 && out.sups.iter().all(|s| s % 2 == 1));
        assert!(out.planes.iter().all(|(n, d)| d.len() == n * n && d.iter().all(|v| v.re.is_finite())));
    }
}
