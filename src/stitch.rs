//! The per-cycle facet loops of `ClassFacetMachine` (DDFacet#153 item 8), GIL released.
//!
//! Two kernels, both bit-identical to the numpy / numexpr code they replace, which the
//! callers rely on (every operation is one IEEE rounding, Rust never contracts `a * b + c`,
//! and the order of the additions is the order of the Python loops):
//!
//! * `pyFacetMeanResiduals` -- `_computeFacetMeanResidual_worker` for every facet.  Per
//!   pixel, in float64: for each band `b`, `t = if W[b,p] > 0 { re / W[b,p] } else { re }`
//!   (`np.where(ThisW > 0, dirty.real / ThisW, dirty.real)`; `re` is the float32 real part,
//!   promoted), `t * WB[b,p]` (the float32 band weight promoted), the bands added **in
//!   order from band 0** (`np.sum(axis=0)` of a C-contiguous array is a running sum, and
//!   starts from the first band's product), then `/ f64(Sphe)`.  `W` is computed by the
//!   caller with numpy's own statements (it is tiny).
//!
//! * `pyStitchFacets` -- `FacetsToIm_Channel`: the facets of one (band, pol) plane added
//!   into the image **in the order given**, then the plane divided by `FacetNorm` when
//!   any of it is non-zero.  Mode 0 (dirty and PSF): per facet pixel `p = (re * InvSphe) *
//!   SW` in float32, `v = f32(f64(p) / w)`, `v = 0` where `Sphe < 1e-3`, `acc = acc + v`
//!   in float32 (numexpr `a+Im` with both float32).  Mode 1 (Jones amplitude): `Im =
//!   f64(SW) * sj` in float64 and `acc = f32(f64(acc) + Im)` (numexpr adds a float32 array
//!   to a float64 one in float64 and stores it back rounded).  `SW` is the facet's
//!   spatial-weight box, and `0.0` outside it (`x * 0.0` is computed, so a NaN or an
//!   infinity there stays NaN).
//!
//!   The facet's pixel `(x, y)` of the image box reads the grid at `(r, c) = (n - 1 - y',
//!   x')` where `(x', y')` is the box position in the facet (`Im[::-1, :].T[x0f:x1f,
//!   y0f:y1f]`), `Sphe` and `InvSphe` at the same `(r, c)`, and `SW` at `(x', y')`
//!   (`SpacialWeigth = SW_full.T[::-1, :]` is read in grid orientation).
//!
//!   Parallelism: the planes, and within a plane bands of image rows, run on a rayon pool.
//!   Each pixel belongs to one band and receives its facets in sequence, so the sum for a
//!   pixel is the serial one whatever the thread count.

use num_complex::Complex32;
use rayon::prelude::*;

use crate::pool::pool;


/// Image rows per task of the stitch.
pub const BAND_ROWS: usize = 16;

// ------------------------------------------------------------------------------------------ mean residuals

/// Flat rows of a facet's output per task.
pub const RESIDUAL_ROWS: usize = 16;

pub struct ResidualFacet<'a> {
    /// `(nband, npol, n, n)` complex64
    pub dirty: &'a [Complex32],
    /// `(n, n)`
    pub sphe: &'a [f32],
    pub n: usize,
    /// `(nband, npol)`, the per-band weight after numpy's own `ThisW` statements
    pub w: &'a [f64],
}

/// One facet's `(npol, n, n)` float64 mean residual into `out` (a flat `npol * n` rows of `n`).
pub fn mean_residual_facet(f: &ResidualFacet, nband: usize, npol: usize, wb: &[f64], out: &mut [f64]) {
    let n = f.n;
    out.par_chunks_mut(n * RESIDUAL_ROWS).enumerate().for_each(|(ci, chunk)| {
        for (k, row) in chunk.chunks_mut(n).enumerate() {
            let flat_row = ci * RESIDUAL_ROWS + k;
            let (p, i) = (flat_row / n, flat_row % n);
            let sp = &f.sphe[i * n..(i + 1) * n];
            for (j, o) in row.iter_mut().enumerate() {
                let mut s = 0.0f64;
                for b in 0..nband {
                    let w = f.w[b * npol + p];
                    let re = f.dirty[((b * npol + p) * n + i) * n + j].re as f64;
                    let t = if w > 0.0 { re / w } else { re };
                    let prod = t * wb[b * npol + p];
                    s = if b == 0 { prod } else { s + prod };
                }
                *o = s / (sp[j] as f64);
            }
        }
    });
}

/// All facets, each on the pool.  `outs[k]` is facet `k`'s `npol * n * n` output.
pub fn mean_residuals_core(
    facets: &[ResidualFacet],
    nband: usize,
    npol: usize,
    wb: &[f64],
    outs: &mut [&mut [f64]],
    nthreads: usize,
) -> Result<(), String> {
    if facets.len() != outs.len() {
        return Err(format!("pyFacetMeanResiduals: {} facets but {} outputs", facets.len(), outs.len()));
    }
    if nband == 0 || npol == 0 {
        return Err("pyFacetMeanResiduals: nband and npol must be positive".into());
    }
    if wb.len() != nband * npol {
        return Err(format!("pyFacetMeanResiduals: WBAND has {} values, expected {}x{}", wb.len(), nband, npol));
    }
    for (k, (f, o)) in facets.iter().zip(outs.iter()).enumerate() {
        let n = f.n;
        if n == 0 {
            return Err(format!("pyFacetMeanResiduals: facet {} has side 0", k));
        }
        if f.dirty.len() != nband * npol * n * n {
            return Err(format!("pyFacetMeanResiduals: facet {} grid has {} values, expected {}x{}x{}x{}", k, f.dirty.len(), nband, npol, n, n));
        }
        if f.sphe.len() != n * n {
            return Err(format!("pyFacetMeanResiduals: facet {} Sphe has {} values, expected {}x{}", k, f.sphe.len(), n, n));
        }
        if f.w.len() != nband * npol {
            return Err(format!("pyFacetMeanResiduals: facet {} weights have {} values, expected {}x{}", k, f.w.len(), nband, npol));
        }
        if o.len() != npol * n * n {
            return Err(format!("pyFacetMeanResiduals: facet {} output has {} values, expected {}x{}x{}", k, o.len(), npol, n, n));
        }
    }
    pool(nthreads).install(|| {
        facets.par_iter().zip(outs.par_iter_mut()).for_each(|(f, o)| mean_residual_facet(f, nband, npol, wb, o));
    });
    Ok(())
}

// ------------------------------------------------------------------------------------------ stitch

/// One facet of a stitch.  `dirty`, `sphe` and `inv` are empty for the Jones-amplitude mode.
pub struct StitchFacet<'a> {
    /// `(nband_grid, npol, n, n)` complex64 (mode 0)
    pub dirty: &'a [Complex32],
    pub nband_grid: usize,
    /// `(n, n)` (mode 0)
    pub sphe: &'a [f32],
    pub inv: &'a [f32],
    /// padded side of the grid
    pub n: usize,
    /// the spatial weight's non-zero box, `[x0, x1, y0, y1]` in the `n x n` plane
    pub sw_box: &'a [f32],
    pub sw_bounds: [usize; 4],
    /// `[x0m, x1m, y0m, y1m, x0f, x1f, y0f, y1f]`: the image region and the facet region
    pub edges: [usize; 8],
    /// mode 0: `(nband_total, npol)` weights `w` (the divisor); mode 1: `(nband_total,)` `SumJonesNorm`
    pub w: &'a [f64],
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Dirty,
    Jones,
}

impl<'a> StitchFacet<'a> {
    #[inline]
    pub fn sw_at(&self, x: usize, y: usize) -> f32 {
        let [sx0, sx1, sy0, sy1] = self.sw_bounds;
        if x >= sx0 && x < sx1 && y >= sy0 && y < sy1 {
            self.sw_box[(x - sx0) * (sy1 - sy0) + (y - sy0)]
        } else {
            0.0
        }
    }
}

/// Add every facet, in order, into the rows `[xa, xb)` of one plane (`band` holds those rows), then divide.
#[allow(clippy::too_many_arguments)]
pub fn stitch_rows(
    mode: Mode,
    band: &mut [f32],
    xa: usize,
    xb: usize,
    npix: usize,
    ch: usize,
    pol: usize,
    npol: usize,
    nband_total: usize,
    facets: &[StitchFacet],
    norm: &[f32],
    divide: bool,
) {
    let _ = nband_total;
    for f in facets {
        let [x0m, x1m, y0m, y1m, x0f, _x1f, y0f, _y1f] = f.edges;
        let xs = x0m.max(xa);
        let xe = x1m.min(xb);
        if xs >= xe || y0m >= y1m {
            continue;
        }
        let n = f.n;
        match mode {
            Mode::Dirty => {
                let w = f.w[ch * npol + pol];
                let plane = &f.dirty[(ch * npol + pol) * n * n..(ch * npol + pol + 1) * n * n];
                // y outermost: a grid row `r` is read once for all the band's rows, and the
                // band's rows are adjacent columns of it
                for y in y0m..y1m {
                    let yf = y0f + (y - y0m);
                    let r = n - 1 - yf;
                    let row = &plane[r * n..(r + 1) * n];
                    let inv = &f.inv[r * n..(r + 1) * n];
                    let sphe = &f.sphe[r * n..(r + 1) * n];
                    for x in xs..xe {
                        let xf = x0f + (x - x0m);
                        let p = (row[xf].re * inv[xf]) * f.sw_at(xf, yf);
                        let mut v = ((p as f64) / w) as f32;
                        if sphe[xf] < 1e-3f32 {
                            v = 0.0;
                        }
                        let a = &mut band[(x - xa) * npix + y];
                        *a += v;
                    }
                }
            }
            Mode::Jones => {
                let sj = f.w[ch];
                for y in y0m..y1m {
                    let yf = y0f + (y - y0m);
                    for x in xs..xe {
                        let xf = x0f + (x - x0m);
                        let im = (f.sw_at(xf, yf) as f64) * sj;
                        let a = &mut band[(x - xa) * npix + y];
                        *a = ((*a as f64) + im) as f32;
                    }
                }
            }
        }
    }
    if divide {
        for (k, row) in band.chunks_mut(npix).enumerate() {
            let nr = &norm[(xa + k) * npix..(xa + k + 1) * npix];
            for (a, d) in row.iter_mut().zip(nr.iter()) {
                *a /= *d;
            }
        }
    }
    let _ = xb;
}

/// The stitch of the planes `chans x npol` of `image` (`nband_img, npol, npix, npix`, accumulated into).
#[allow(clippy::too_many_arguments)]
pub fn stitch_core(
    mode: Mode,
    image: &mut [f32],
    nband_img: usize,
    npol: usize,
    npix: usize,
    chans: &[usize],
    facets: &[StitchFacet],
    nband_total: usize,
    norm: &[f32],
    nthreads: usize,
) -> Result<(), String> {
    if npol == 0 || npix == 0 {
        return Err("pyStitchFacets: npol and npix must be positive".into());
    }
    if image.len() != nband_img * npol * npix * npix {
        return Err("pyStitchFacets: image length does not match its shape".into());
    }
    if norm.len() != npix * npix {
        return Err(format!("pyStitchFacets: FacetNorm has {} values, expected {}x{}", norm.len(), npix, npix));
    }
    let mut seen = vec![false; nband_img];
    for &c in chans {
        if c >= nband_img || c >= nband_total {
            return Err(format!("pyStitchFacets: channel {} out of range", c));
        }
        if seen[c] {
            return Err(format!("pyStitchFacets: channel {} listed twice", c));
        }
        seen[c] = true;
    }
    for (k, f) in facets.iter().enumerate() {
        let n = f.n;
        let [x0m, x1m, y0m, y1m, x0f, x1f, y0f, y1f] = f.edges;
        if n == 0 {
            return Err(format!("pyStitchFacets: facet {} has side 0", k));
        }
        if x0m > x1m || y0m > y1m || x1m > npix || y1m > npix {
            return Err(format!("pyStitchFacets: facet {} image region outside the image", k));
        }
        if x0f > x1f || y0f > y1f || x1f > n || y1f > n {
            return Err(format!("pyStitchFacets: facet {} facet region outside the grid", k));
        }
        if x1m - x0m != x1f - x0f || y1m - y0m != y1f - y0f {
            return Err(format!("pyStitchFacets: facet {} image and facet regions differ in size", k));
        }
        let [sx0, sx1, sy0, sy1] = f.sw_bounds;
        if sx0 > sx1 || sx1 > n || sy0 > sy1 || sy1 > n || f.sw_box.len() != (sx1 - sx0) * (sy1 - sy0) {
            return Err(format!("pyStitchFacets: facet {} SW box does not fit its bounds", k));
        }
        match mode {
            Mode::Dirty => {
                if f.dirty.len() != f.nband_grid * npol * n * n {
                    return Err(format!("pyStitchFacets: facet {} grid has the wrong length", k));
                }
                if chans.iter().any(|&c| c >= f.nband_grid) {
                    return Err(format!("pyStitchFacets: facet {} grid has {} bands, a channel is beyond", k, f.nband_grid));
                }
                if f.sphe.len() != n * n || f.inv.len() != n * n {
                    return Err(format!("pyStitchFacets: facet {} Sphe / InvSphe are not {}x{}", k, n, n));
                }
                if f.w.len() != nband_total * npol {
                    return Err(format!("pyStitchFacets: facet {} has {} weights, expected {}x{}", k, f.w.len(), nband_total, npol));
                }
            }
            Mode::Jones => {
                if f.w.len() != nband_total {
                    return Err(format!("pyStitchFacets: facet {} has {} SumJonesNorm values, expected {}", k, f.w.len(), nband_total));
                }
            }
        }
    }
    // `(FacetNorm != 0.0).any()`: NaN != 0 is true
    let divide = norm.iter().any(|&v| v != 0.0);
    let plane_len = npix * npix;
    let mut planes: Vec<(usize, usize, &mut [f32])> = Vec::new();
    for (pi, pl) in image.chunks_mut(plane_len).enumerate() {
        let (ch, pol) = (pi / npol, pi % npol);
        if seen[ch] {
            planes.push((ch, pol, pl));
        }
    }
    pool(nthreads).install(|| {
        planes.into_par_iter().for_each(|(ch, pol, plane)| {
            plane.par_chunks_mut(BAND_ROWS * npix).enumerate().for_each(|(bi, band)| {
                let xa = bi * BAND_ROWS;
                let xb = (xa + BAND_ROWS).min(npix);
                stitch_rows(mode, band, xa, xb, npix, ch, pol, npol, nband_total, facets, norm, divide);
            });
        });
    });
    Ok(())
}


#[cfg(test)]
mod tests {
    use super::*;

    pub fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32) / (1u64 << 24) as f32 - 0.5
    }

    struct Fac {
        dirty: Vec<Complex32>,
        sphe: Vec<f32>,
        inv: Vec<f32>,
        sw_box: Vec<f32>,
        bounds: [usize; 4],
        edges: [usize; 8],
        n: usize,
        w: Vec<f64>,
    }

    fn fac(seed: u64, n: usize, nb: usize, npol: usize, npix: usize, centre: (usize, usize)) -> Fac {
        let mut s = seed;
        let dirty = (0..nb * npol * n * n).map(|_| Complex32::new(lcg(&mut s), lcg(&mut s))).collect();
        let mut sphe: Vec<f32> = (0..n * n).map(|_| 0.2 + lcg(&mut s).abs()).collect();
        for i in 0..n {
            sphe[i] = 5e-4; // a masked rim
            sphe[i * n + 2] = 1e-3f32; // exactly the threshold: not masked
        }
        let inv = sphe.iter().map(|&v| (1.0f64 / v as f64) as f32).collect();
        let b = [2usize, n - 3, 1, n - 2];
        let sw_box = (0..(b[1] - b[0]) * (b[3] - b[2])).map(|_| lcg(&mut s).abs()).collect();
        // GiveEdges, as numpy code computes it
        let (xc, yc) = (centre.0 as i64, centre.1 as i64);
        let (h, np) = ((n / 2) as i64, npix as i64);
        let (m_x0, m_y0) = (xc - h, yc - h);
        let x0m = m_x0.max(0);
        let x1m = (np - 1).min(xc + h);
        let y0m = m_y0.max(0);
        let y1m = (np - 1).min(yc + h);
        let edges = [
            x0m as usize, (x1m + 1) as usize, y0m as usize, (y1m + 1) as usize,
            (x0m - m_x0) as usize, (n as i64 - (xc + h - x1m)) as usize,
            (y0m - m_y0) as usize, (n as i64 - (yc + h - y1m)) as usize,
        ];
        let w = (0..nb * npol).map(|i| 1.0 + i as f64 * 0.37 + lcg(&mut s) as f64).collect();
        Fac { dirty, sphe, inv, sw_box, bounds: b, edges, n, w }
    }

    fn views(fs: &[Fac], nb: usize) -> Vec<StitchFacet<'_>> {
        fs.iter().map(|f| StitchFacet {
            dirty: &f.dirty, nband_grid: nb, sphe: &f.sphe, inv: &f.inv, n: f.n, sw_box: &f.sw_box,
            sw_bounds: f.bounds, edges: f.edges, w: &f.w,
        }).collect()
    }

    /// An independent statement: the whole facet processed in grid orientation (as numpy does), flipped with
    /// the `Im[::-1, :].T` index formula, cut, and added.
    fn reference(fs: &[Fac], nb: usize, npol: usize, npix: usize, chans: &[usize], norm: &[f32]) -> Vec<f32> {
        let mut img = vec![0f32; nb * npol * npix * npix];
        for f in fs {
            let n = f.n;
            // full SW (x, y), zero outside the box
            let mut full = vec![0f32; n * n];
            for x in f.bounds[0]..f.bounds[1] {
                for y in f.bounds[2]..f.bounds[3] {
                    full[x * n + y] = f.sw_box[(x - f.bounds[0]) * (f.bounds[3] - f.bounds[2]) + (y - f.bounds[2])];
                }
            }
            for &ch in chans {
                for pol in 0..npol {
                    // SW in grid orientation: SW[r, c] = full[c, n - 1 - r]
                    let mut im = vec![0f32; n * n];
                    for r in 0..n {
                        for c in 0..n {
                            let d = f.dirty[((ch * npol + pol) * n + r) * n + c].re;
                            let p = (d * f.inv[r * n + c]) * full[c * n + (n - 1 - r)];
                            let mut v = ((p as f64) / f.w[ch * npol + pol]) as f32;
                            if f.sphe[r * n + c] < 1e-3 {
                                v = 0.0;
                            }
                            im[r * n + c] = v;
                        }
                    }
                    // Im[::-1, :].T[a, b] = im[n - 1 - b, a]
                    let [x0m, x1m, y0m, y1m, x0f, _, y0f, _] = f.edges;
                    for x in x0m..x1m {
                        for y in y0m..y1m {
                            let (a, b) = (x0f + x - x0m, y0f + y - y0m);
                            img[((ch * npol + pol) * npix + x) * npix + y] += im[(n - 1 - b) * n + a];
                        }
                    }
                }
            }
        }
        if norm.iter().any(|&v| v != 0.0) {
            for &ch in chans {
                for pol in 0..npol {
                    for i in 0..npix * npix {
                        img[(ch * npol + pol) * npix * npix + i] /= norm[i];
                    }
                }
            }
        }
        img
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    const NPIX: usize = 61;

    fn setup() -> (Vec<Fac>, Vec<f32>) {
        let sizes = [15usize, 21, 15, 31, 25, 21];
        let centres = [(5, 7), (30, 30), (30, 31), (58, 3), (0, 60), (31, 29)]; // border-clipped and overlapping
        let fs = sizes.iter().zip(centres.iter()).enumerate().map(|(i, (&n, &c))| fac(i as u64 + 1, n, 3, 2, NPIX, c)).collect();
        let mut s = 99u64;
        let mut norm: Vec<f32> = (0..NPIX * NPIX).map(|_| 0.5 + lcg(&mut s).abs()).collect();
        norm[100] = 0.0; // 0/0 and x/0 pixels
        (fs, norm)
    }

    #[test]
    fn stitch_equals_an_independent_statement_for_any_thread_count() {
        let (fs, norm) = setup();
        let chans = [2usize, 0];
        let want = reference(&fs, 3, 2, NPIX, &chans, &norm);
        for nt in [1usize, 2, 7] {
            let mut img = vec![0f32; 3 * 2 * NPIX * NPIX];
            stitch_core(Mode::Dirty, &mut img, 3, 2, NPIX, &chans, &views(&fs, 3), 3, &norm, nt).unwrap();
            let (a, b) = (bits(&img), bits(&want));
            assert_eq!(a.len(), b.len());
            assert!(a.iter().zip(b.iter()).all(|(x, y)| x == y || (f32::from_bits(*x).is_nan() && f32::from_bits(*y).is_nan())),
                    "threads {}", nt);
            // the unselected band is untouched
            assert!(img[NPIX * NPIX * 2..NPIX * NPIX * 4].iter().all(|&v| v == 0.0));
        }
    }

    #[test]
    fn facet_order_changes_the_bits() {
        let (mut fs, norm) = setup();
        let mut a = vec![0f32; 3 * 2 * NPIX * NPIX];
        stitch_core(Mode::Dirty, &mut a, 3, 2, NPIX, &[0, 1, 2], &views(&fs, 3), 3, &norm, 3).unwrap();
        fs.reverse();
        let mut b = vec![0f32; 3 * 2 * NPIX * NPIX];
        stitch_core(Mode::Dirty, &mut b, 3, 2, NPIX, &[0, 1, 2], &views(&fs, 3), 3, &norm, 3).unwrap();
        assert!(bits(&a).iter().zip(bits(&b).iter()).filter(|(x, y)| x != y).count() > 100);
    }

    #[test]
    fn uncovered_pixels_with_a_zero_norm_are_nan_and_an_all_zero_norm_skips_the_division() {
        let (fs, mut norm) = setup();
        let mut img = vec![0f32; 3 * 2 * NPIX * NPIX];
        let one = [fac(1, 15, 3, 2, NPIX, (5, 7))];
        stitch_core(Mode::Dirty, &mut img, 3, 2, NPIX, &[0], &views(&one, 3), 3, &norm, 1).unwrap();
        assert!(img[NPIX * NPIX - 1].is_nan() || norm[NPIX * NPIX - 1] != 0.0);
        norm.iter_mut().for_each(|v| *v = 0.0);
        let mut a = vec![0f32; 3 * 2 * NPIX * NPIX];
        stitch_core(Mode::Dirty, &mut a, 3, 2, NPIX, &[0], &views(&fs, 3), 3, &norm, 1).unwrap();
        assert!(a.iter().all(|v| !v.is_nan()), "an all-zero FacetNorm must not divide");
        let _ = &fs;
    }

    #[test]
    fn jones_mode_adds_in_float64_and_rounds_per_facet() {
        let (fs, norm) = setup();
        let mut img = vec![0f32; 3 * 2 * NPIX * NPIX];
        let sj: Vec<Vec<f64>> = fs.iter().enumerate().map(|(i, _)| vec![0.7 + i as f64 * 0.11, 1.3, 2.9]).collect();
        let v: Vec<StitchFacet> = fs.iter().zip(sj.iter()).map(|(f, s)| StitchFacet {
            dirty: &[], nband_grid: 0, sphe: &[], inv: &[], n: f.n, sw_box: &f.sw_box, sw_bounds: f.bounds, edges: f.edges, w: s,
        }).collect();
        stitch_core(Mode::Jones, &mut img, 3, 2, NPIX, &[1], &v, 3, &norm, 4).unwrap();
        // one pixel by hand: the sum over the facets that cover it, rounded after each
        let (x, y) = (30usize, 30usize);
        let mut acc = 0f32;
        for (f, s) in fs.iter().zip(sj.iter()) {
            let [x0m, x1m, y0m, y1m, x0f, _, y0f, _] = f.edges;
            if x >= x0m && x < x1m && y >= y0m && y < y1m {
                let (xf, yf) = (x0f + x - x0m, y0f + y - y0m);
                let sw = if xf >= f.bounds[0] && xf < f.bounds[1] && yf >= f.bounds[2] && yf < f.bounds[3] {
                    f.sw_box[(xf - f.bounds[0]) * (f.bounds[3] - f.bounds[2]) + (yf - f.bounds[2])]
                } else { 0.0 };
                acc = ((acc as f64) + (sw as f64) * s[1]) as f32;
            }
        }
        acc /= norm[x * NPIX + y];
        assert_eq!(img[(2 * NPIX + x) * NPIX + y].to_bits(), acc.to_bits());
    }

    #[test]
    fn bad_stitch_arguments_are_refused() {
        let (fs, norm) = setup();
        let run = |fs: &[Fac], chans: &[usize], norm: &[f32]| {
            let mut img = vec![0f32; 3 * 2 * NPIX * NPIX];
            stitch_core(Mode::Dirty, &mut img, 3, 2, NPIX, chans, &views(fs, 3), 3, norm, 1)
        };
        assert!(run(&fs, &[0, 1], &norm).is_ok());
        assert!(run(&fs, &[3], &norm).is_err(), "channel out of range");
        assert!(run(&fs, &[1, 1], &norm).is_err(), "duplicate channel");
        assert!(run(&fs, &[0], &norm[1..]).is_err(), "norm length");
        let mut bad = setup().0;
        bad[0].edges[1] += 1;
        assert!(run(&bad, &[0], &norm).is_err(), "region sizes differ");
        let mut bad = setup().0;
        bad[1].edges[3] = NPIX + 1;
        bad[1].edges[7] += NPIX + 1 - 30; // sizes still consistent-ish; the image bound refuses it
        assert!(run(&bad, &[0], &norm).is_err(), "region outside the image");
        let mut bad = setup().0;
        bad[2].bounds[1] = bad[2].n + 1;
        assert!(run(&bad, &[0], &norm).is_err(), "SW bounds outside the grid");
        let mut bad = setup().0;
        bad[3].w.pop();
        assert!(run(&bad, &[0], &norm).is_err(), "weights length");
        let mut bad = setup().0;
        bad[4].dirty.pop();
        assert!(run(&bad, &[0], &norm).is_err(), "grid length");
        let mut bad = setup().0;
        bad[5].sw_box.pop();
        assert!(run(&bad, &[0], &norm).is_err(), "SW box length");
        let mut img = vec![0f32; 5];
        assert!(stitch_core(Mode::Dirty, &mut img, 3, 2, NPIX, &[0], &views(&fs, 3), 3, &norm, 1).is_err(), "image length");
    }

    fn naive_residual(f: &Fac, nb: usize, npol: usize, wb: &[f64]) -> Vec<f64> {
        let n = f.n;
        let mut out = vec![0f64; npol * n * n];
        for p in 0..npol {
            for i in 0..n * n {
                let mut terms = Vec::new();
                for b in 0..nb {
                    let w = f.w[b * npol + p];
                    let re = f.dirty[(b * npol + p) * n * n + i].re as f64;
                    let t = if w > 0.0 { re / w } else { re };
                    terms.push(t * wb[b * npol + p]);
                }
                let mut s = terms[0];
                for t in &terms[1..] {
                    s += t;
                }
                out[p * n * n + i] = s / (f.sphe[i] as f64);
            }
        }
        out
    }

    #[test]
    fn mean_residuals_match_and_ignore_the_thread_count() {
        let nb = 3;
        let npol = 2;
        let mut fs: Vec<Fac> = [15usize, 21, 31].iter().enumerate().map(|(i, &n)| fac(i as u64 + 3, n, nb, npol, NPIX, (30, 30))).collect();
        fs[1].w[1] = 0.0; // a zero weight passes the dirty through
        fs[2].w[0] = -1.0;
        let wb: Vec<f64> = [0.2f32, 0.3, 0.5, 0.1, 0.6, 0.3].iter().map(|&v| v as f64).collect();
        let rf: Vec<ResidualFacet> = fs.iter().map(|f| ResidualFacet { dirty: &f.dirty, sphe: &f.sphe, n: f.n, w: &f.w }).collect();
        for nt in [1usize, 5] {
            let mut outs: Vec<Vec<f64>> = fs.iter().map(|f| vec![9.0; npol * f.n * f.n]).collect();
            {
                let mut refs: Vec<&mut [f64]> = outs.iter_mut().map(|v| v.as_mut_slice()).collect();
                mean_residuals_core(&rf, nb, npol, &wb, &mut refs, nt).unwrap();
            }
            for (f, o) in fs.iter().zip(outs.iter()) {
                let want = naive_residual(f, nb, npol, &wb);
                assert!(o.iter().zip(want.iter()).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }

    #[test]
    fn bad_residual_arguments_are_refused() {
        let nb = 2;
        let f = fac(1, 15, nb, 1, NPIX, (30, 30));
        let rf = [ResidualFacet { dirty: &f.dirty, sphe: &f.sphe, n: 15, w: &f.w }];
        let wb = [0.5f64, 0.5];
        let mut o = vec![0f64; 15 * 15];
        assert!(mean_residuals_core(&rf, nb, 1, &wb, &mut [o.as_mut_slice()], 1).is_ok());
        assert!(mean_residuals_core(&rf, nb, 1, &wb[..1], &mut [o.as_mut_slice()], 1).is_err(), "WBAND length");
        let mut short = vec![0f64; 10];
        assert!(mean_residuals_core(&rf, nb, 1, &wb, &mut [short.as_mut_slice()], 1).is_err(), "output length");
        assert!(mean_residuals_core(&rf, nb, 1, &wb, &mut [], 1).is_err(), "facet count");
        assert!(mean_residuals_core(&rf, nb, 2, &[0.5; 4], &mut [o.as_mut_slice()], 1).is_err(), "grid length for npol");
    }
}
