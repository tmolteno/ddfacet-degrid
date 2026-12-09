//! The degridding kernel: a faithful port of the no-Jones and Jones paths of
//! DDFacet/Gridder/degridder.h. Reads model visibilities off the grid and
//! subtracts them from the data, one row at a time.
//!
//! The kernel has no locks of its own.  [`degridder`] writes `vis` unchecked, which is
//! what a caller whose buffer is private to the call wants (killMS's per-task model buffer;
//! DDFacet's degrid batch, whose block partition gives every (row, channel) slot one writer).
//! When several callers may subtract into one shared `vis` they take a lock per row:
//! [`degridder_row_locked`] runs the same arithmetic under locks the caller provides
//! ([`RowLocker`]).  The lock orders writers and never changes what a writer computes, so
//! the two entry points give the same bits for the same inputs.

use crate::blockmap::BlockMap;
use crate::corr::{CorrectionCalculator, Decorrelation};
use crate::jones::{JonesParams, JonesServer, Mat2};
use crate::stokes::{degrid_convert, CorrFormat, OutStokes};
use num_complex::Complex64;

const C_LIGHT: f64 = 299792458.0;
const PI: f64 = std::f64::consts::PI;

/// The buffer the degridder subtracts the model into (DDFacet#37).
///
/// A batch runs several range threads over **one** `vis`, and each writes only the
/// (row, channel) slots of the blocks it owns.  Handing each of them a full-length
/// `&mut [Complex32]` was undefined behaviour even with every write serialised: the
/// compiler may assume a `&mut` is exclusive, and cache or reorder across the lock.  This
/// is a raw pointer and a length, accessed one element at a time, so no `&mut` over the
/// shared buffer ever exists.  An exclusive caller builds it safely from a slice
/// ([`VisOut::new`]).  A sharing caller uses the `unsafe` [`VisOut::from_raw`] and takes
/// on the disjoint-writers contract there.  Every access is bounds-checked, as the slice
/// indexing it replaces was.
pub struct VisOut<'a> {
    ptr: *mut num_complex::Complex32,
    len: usize,
    _life: std::marker::PhantomData<&'a mut [num_complex::Complex32]>,
}

impl<'a> VisOut<'a> {
    /// An exclusive buffer.
    pub fn new(v: &'a mut [num_complex::Complex32]) -> Self {
        VisOut { ptr: v.as_mut_ptr(), len: v.len(), _life: std::marker::PhantomData }
    }

    /// # Safety
    ///
    /// `ptr` must be valid for `len` elements for `'a`, and every concurrent holder of a
    /// `VisOut` over the same memory must write disjoint elements (or serialise its
    /// writes to shared ones).  No `&`/`&mut` to the memory may be live meanwhile.
    pub unsafe fn from_raw(ptr: *mut num_complex::Complex32, len: usize) -> Self {
        VisOut { ptr, len, _life: std::marker::PhantomData }
    }

    #[inline]
    fn get(&self, i: usize) -> num_complex::Complex32 {
        assert!(i < self.len, "vis index {} out of range {}", i, self.len);
        // SAFETY: in bounds, and the constructor's contract covers concurrent writers
        unsafe { self.ptr.add(i).read() }
    }

    #[inline]
    fn set(&mut self, i: usize, v: num_complex::Complex32) {
        assert!(i < self.len, "vis index {} out of range {}", i, self.len);
        // SAFETY: as `get`
        unsafe { self.ptr.add(i).write(v) }
    }
}

/// Spectral-basis mode of the model grid (killMS#70).
///
/// The grid then holds `n_basis` planes (`n_grid_chan == n_basis`), the facet grids of the
/// spectral basis images `G_b`, and band `c`'s grid is `sum_b weights[c][b] * G_b`.  Every step
/// that produces a grid (cut, normalisation, FFT) is linear and frequency independent, so
/// degridding with the combined cell is the degrid of the band grid.  The kernel never
/// builds the band grid: it correlates each basis plane with the CF and weights the
/// `n_basis` results, which is the same sum by linearity (the weights are real).
///
/// Per-channel weights (meerkat_imaging#52).  A band's weights are one spectrum sample per
/// *degrid band*, so the predicted spectrum is piecewise constant across a band: on a bright
/// steep-spectrum source that is a +-1 % square wave and an image artefact.  With `per_chan`
/// the weights are evaluated per *visibility channel* instead and the BDA blocks, which span
/// several channels, are kept as they are: the block still does its `n_basis` grid x CF
/// correlations once (the expensive part), and only the cheap weighted sum over the basis
/// is redone for each channel of the block, so the model spectrum is exact at every
/// channel for the price of `n_basis` 2x2 multiply-adds per (row, channel).
#[derive(Clone, Copy)]
pub struct BasisWeights<'a> {
    /// `per_chan == false`: (n_bands, n_basis), row-major: the weight of basis `b` in band
    /// `c` at `c * n_basis + b`, band chosen by `chan_mapping[ch_start]`.
    /// `per_chan == true`: (n_chan, n_basis), row-major: the row for visibility channel
    /// `vis_chan` (an index into this call's channel axis) is `vis_chan` itself;
    /// `chan_mapping` then only decides whether a block is predicted (`>= 0`).
    pub weights: &'a [f64],
    pub n_basis: usize,
    pub per_chan: bool,
}

impl BasisWeights<'_> {
    pub fn n_bands(&self) -> usize {
        self.weights.len().checked_div(self.n_basis).unwrap_or(0)
    }
}

pub struct DegridArgs<'a> {
    /// model image planes (n_grid_chan, n_grid_pol, n_grid_y, n_grid_x); in basis mode
    /// `n_grid_chan` is the number of basis planes
    pub grid: &'a [num_complex::Complex32],
    /// `Some`: the grid holds spectral basis planes and `chan_mapping` names the *band*
    /// (a row of the weights) -- see [`BasisWeights`].  `None` is the band grid, unchanged.
    pub basis: Option<BasisWeights<'a>>,
    pub n_grid_chan: usize,
    pub n_grid_pol: usize,
    pub n_grid_x: usize,
    pub n_grid_y: usize,
    /// visibilities are subtracted in place: n_rows * n_chan * n_corr
    pub vis: VisOut<'a>,
    pub n_corr: usize,
    pub n_chan: usize,
    pub uvw: &'a [f64],
    pub n_rows: usize,
    /// The **blocks** this call may write, as block indices `[block_lo, block_hi)`;
    /// `0..usize::MAX` for a single call, which writes them all.
    ///
    /// Blocks are the right unit, and rows are not.  A block owns its own (row, channel)
    /// slots -- the encoding partitions the channel range, so a slot belongs to exactly one
    /// block -- and its setup (the grid x CF correlation, and the per-block decorrelation
    /// and mode-2 Jones samples taken at `valid_rows[len/2]`) is therefore computed once
    /// and used by all of its rows.  Partitioning *rows* instead would repeat that setup in
    /// every range: measured on the accepted profile as **533 s -> 1279 s**, a 2.4x
    /// regression, because the setup is ~9% of a task and there were 16 ranges.
    ///
    /// Partitioning blocks keeps the setup once per (task, block) **and** makes the writes
    /// disjoint, which is what the batch needs: each (row, channel) still accumulates in
    /// task order, so the result is the single call's, bit for bit.
    pub block_lo: usize,
    pub block_hi: usize,
    /// The section word offset at which block `block_lo` starts (`BlockMap::weights`), or
    /// `None` to find it by walking from block 0.  Only a speed-up: with it the call
    /// starts at `block_lo` and stops at `block_hi` instead of walking every header, which
    /// at ~76 ranges x K tasks per region is walked K x n_ranges times (DDFacet#154).
    pub block_start: Option<usize>,
    pub cfs: &'a [&'a [num_complex::Complex32]],
    pub cfs_conj: &'a [&'a [num_complex::Complex32]],
    /// the CF side (edge length) of each plane, in the same order
    pub cf_sides: &'a [usize],
    pub cf_conj_sides: &'a [usize],
    pub wave_ref_wave: f64,
    pub wmax: f64,
    pub n_wplanes: f64,
    pub overs: i64,
    pub incr_u: f64,
    pub incr_v: f64,
    pub cu: f64,
    pub cv: f64,
    pub l0: f64,
    pub m0: f64,
    pub chan_equidistant: bool,
    pub freqs: &'a [f64],
    pub mapping: &'a [i32],
    pub chan_mapping: &'a [i32],
    pub l_smearing: Option<crate::corr::LSmearing<&'a [f64]>>,
    pub corr_format: CorrFormat,
    pub out_stokes: OutStokes,
    pub n_pol: usize,
}

/// The row locks of a caller whose `vis` is written by several degrids at once.
///
/// DDFacet's row semaphores implement this, in the pyo3 module (`ddfacet-gridder/src/sem.rs`);
/// the kernel has no locks of its own, so a caller whose `vis` is private to the call never
/// reaches any ([`degridder`]).
pub trait RowLocker {
    /// Held for as long as the row must stay exclusive.  Whatever releases the lock happens
    /// when the guard is dropped, so an early return from the kernel (an error inside the
    /// channel loop) cannot leave a row locked.  A locker with nothing to release uses `()`.
    type Guard<'a>
    where
        Self: 'a;

    /// Take the lock for row `irow`; held until the guard is dropped.
    #[must_use]
    fn acquire(&self, irow: usize) -> Self::Guard<'_>;
}

/// A locker borrowed is that locker.
impl<T: RowLocker + ?Sized> RowLocker for &T {
    type Guard<'a> = T::Guard<'a>
    where
        Self: 'a;

    #[inline]
    fn acquire(&self, irow: usize) -> Self::Guard<'_> {
        (**self).acquire(irow)
    }
}

/// The locker of [`degridder`]: never constructed, because its lock is never asked for.
struct NoLocks;

impl RowLocker for NoLocks {
    type Guard<'a> = ()
    where
        Self: 'a;

    fn acquire(&self, _irow: usize) {}
}

#[inline]
fn lrint(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// Degridding with no row locks: `a.vis` must not be written by anyone else while the call
/// runs.
pub fn degridder(a: &mut DegridArgs<'_>, jones: Option<JonesParams<'_>>) -> Result<(), String> {
    run(a, jones, None::<fn() -> Result<NoLocks, String>>)
}

/// [`degridder`] with every row's update under a lock, for a `vis` that other writers may
/// reach while this call runs.
///
/// `locks` is called once per call, after the argument checks, and gives the set the rows are
/// locked from; its error is the call's.  The arithmetic is [`degridder`]'s: the lock orders
/// writers, it does not change what one writer computes.
pub fn degridder_row_locked<L: RowLocker>(
    a: &mut DegridArgs<'_>,
    jones: Option<JonesParams<'_>>,
    locks: impl FnOnce() -> Result<L, String>,
) -> Result<(), String> {
    run(a, jones, Some(locks))
}

fn run<L: RowLocker>(
    a: &mut DegridArgs<'_>,
    jones: Option<JonesParams<'_>>,
    locks: Option<impl FnOnce() -> Result<L, String>>,
) -> Result<(), String> {
    if a.overs < 1 {
        return Err("OverS must be >= 1".to_string());
    }
    let n0 = (1.0 - a.l0 * a.l0 - a.m0 * a.m0).sqrt() - 1.0;

    // NOTE: both axes scale with nGridX, faithful to the C++
    let uvw_scale_u = a.n_grid_x as f64 * a.incr_u;
    let uvw_scale_v = a.n_grid_x as f64 * a.incr_v;
    let offset_x = (a.n_grid_x / 2) as f64;
    let offset_y = (a.n_grid_y / 2) as f64;

    for (sides, name) in [(a.cf_sides, "Lcfs"), (a.cf_conj_sides, "LcfsConj")] {
        for (i, &side) in sides.iter().enumerate() {
            if side % a.overs as usize != 0 {
                return Err(format!(
                    "{} plane {}: CF side {} is not a multiple of OverS {}",
                    name, i, side, a.overs
                ));
            }
        }
    }

    let decorr = Decorrelation::new(a.l_smearing, a.uvw);

    let map = BlockMap::parse(a.mapping)?;

    let mut corr_calc = CorrectionCalculator::new(a.chan_equidistant);
    let mut js = jones.map(JonesServer::new);
    let jones_mode = js.as_ref().map(|j| j.bda_jones_mode()).unwrap_or(0);

    // one lock set per call, taken once here (after the argument checks above): per-row
    // acquisition is then lock-free
    let locker = match locks {
        Some(locks) => Some(locks()?),
        None => None,
    };

    // reusable per-block row list (valid = in range, in block order)
    let mut valid_rows: Vec<usize> = Vec::with_capacity(64);

    if let Some(b) = a.basis {
        if b.n_basis == 0 || a.n_grid_chan != b.n_basis || b.weights.len() % b.n_basis != 0 {
            return Err(format!(
                "basis mode: the grid has {} planes but the weights are {} values of {} per band",
                a.n_grid_chan,
                b.weights.len(),
                b.n_basis
            ));
        }
        if b.per_chan && b.weights.len() != a.n_chan * b.n_basis {
            return Err(format!(
                "basis mode (per channel): {} weights are not {} channels x {} basis planes",
                b.weights.len(),
                a.n_chan,
                b.n_basis
            ));
        }
    }
    let per_chan = a.basis.is_some_and(|b| b.per_chan);
    // the number of channel bands `chan_mapping` indexes: the grid's planes, or in basis
    // mode the rows of the weights.  In per-channel mode the bands are not weight rows
    // any more, so only a negative mapping (skip the block) is refused.
    let n_bands = if per_chan {
        usize::MAX
    } else {
        a.basis.map_or(a.n_grid_chan, |b| b.n_bands())
    };
    // per-channel mode: the n_basis per-basis correlation matrices of the current block
    // (allocated once; the block loop only overwrites them)
    let mut basis_mats: Vec<Mat2> = match a.basis {
        Some(b) if b.per_chan => vec![Mat2::zero(); b.n_basis],
        _ => Vec::new(),
    };

    let (first_block, first_pos) = match a.block_start {
        Some(pos) => (a.block_lo, pos),
        None => (0, 0),
    };
    for (i_block, block) in (first_block..).zip(map.blocks_from(first_block, first_pos)) {
        // Only this range's blocks are written; everything a block computes is its own, so
        // skipping the block skips exactly the work and the writes it would have done.
        if i_block >= a.block_hi {
            break;
        }
        if i_block < a.block_lo {
            continue;
        }
        let block = block?;
        let ch_start = block.ch_start;
        let ch_end = block.ch_end;
        if ch_start >= a.n_chan || ch_end > a.n_chan || ch_start >= ch_end {
            continue;
        }
        let grid_chan = a.chan_mapping[ch_start];
        if grid_chan < 0 || grid_chan as usize >= n_bands {
            continue;
        }
        let grid_chan = grid_chan as usize;
        if let Some(js) = js.as_mut() {
            js.reset_counter();
        }

        // uvw/freq means over *all* rows of the block (no flag filtering)
        let (mut umean, mut vmean, mut wmean) = (0.0f64, 0.0f64, 0.0f64);
        let mut n_vis = 0usize;
        valid_rows.clear();
        for &row in block.rows {
            let irow = row as i64;
            if irow < 0 || irow as usize >= a.n_rows {
                continue;
            }
            let irow = irow as usize;
            let (u, v, w) = (a.uvw[3 * irow], a.uvw[3 * irow + 1], a.uvw[3 * irow + 2]);
            umean += u + w * a.cu;
            vmean += v + w * a.cv;
            wmean += w;
            n_vis += 1;
            valid_rows.push(irow);
        }
        if n_vis == 0 {
            continue;
        }
        umean /= n_vis as f64;
        vmean /= n_vis as f64;
        wmean /= n_vis as f64;

        // the same left-to-right sum as the old indexed loop (clippy::needless_range_loop, Rust 1.100);
        // shared with the gridder's decorrelation frequency (#171)
        let freq_mean = crate::corr::block_mean_freq(a.freqs, ch_start, ch_end);

        let recip_wvl = freq_mean / C_LIGHT;
        let iwplane = lrint(
            (a.n_wplanes - 1.0) * wmean.abs() * (a.wave_ref_wave * recip_wvl) / a.wmax,
        );
        if iwplane < 0 || iwplane as f64 >= a.n_wplanes {
            continue;
        }
        let iwplane = iwplane as usize;
        let cf_list = if wmean > 0.0 { a.cfs } else { a.cfs_conj };
        let cf = *cf_list
            .get(iwplane)
            .ok_or_else(|| format!("W plane {} out of range", iwplane))?;

        // per-plane support, as in the C++ and in the gridding kernel
        let n_conv = *if wmean > 0.0 { a.cf_sides } else { a.cf_conj_sides }
            .get(iwplane)
            .ok_or_else(|| format!("W plane {} has no CF side", iwplane))?;
        let support_cf = n_conv / a.overs as usize;
        let patch_len = support_cf * support_cf;
        let sup_x = (n_conv / a.overs as usize - 1) / 2;
        let sup_y = sup_x;

        let pos_x = uvw_scale_u * umean * recip_wvl + offset_x;
        let pos_y = uvw_scale_v * vmean * recip_wvl + offset_y;
        let loc_x = lrint(pos_x);
        let loc_y = lrint(pos_y);
        if (loc_x - sup_x as i64) < 0
            || (loc_x + sup_x as i64) >= a.n_grid_x as i64
            || (loc_y - sup_y as i64) < 0
            || (loc_y + sup_y as i64) >= a.n_grid_y as i64
        {
            continue;
        }
        let loc_x = loc_x as usize;
        let loc_y = loc_y as usize;

        let off_x = lrint((loc_x as f64 - pos_x) * a.overs as f64) + (n_conv as i64 - 1) / 2;
        let off_y = lrint((loc_y as f64 - pos_y) * a.overs as f64) + (n_conv as i64 - 1) / 2;
        let io = off_y - sup_y as i64 * a.overs;
        let jo = off_x - sup_x as i64 * a.overs;
        if io < 0 || jo < 0 || io >= a.overs || jo >= a.overs {
            continue;
        }
        let cfoff = (io * a.overs + jo) as usize * patch_len;
        let span_x = 2 * sup_x + 1;
        let span_y = 2 * sup_y + 1;
        if cfoff + span_x * span_y > cf.len() {
            continue;
        }
        let patch = &cf[cfoff..];

        // Jones mode 2: one mean-Jones update per block (taken first: per-channel mode
        // applies it to each basis matrix, the band mode to the summed one)
        let mut jones2: Option<(Mat2, Mat2)> = None;
        if jones_mode == 2 {
            let js = js.as_mut().unwrap();
            let mid_row = valid_rows[valid_rows.len() / 2];
            let mid_chan = (ch_start + ch_end) / 2;
            let uvw_mid = [
                a.uvw[3 * mid_row],
                a.uvw[3 * mid_row + 1],
                a.uvw[3 * mid_row + 2],
            ];
            js.update_jones(mid_row, mid_chan, &uvw_mid, false, false)?;
            jones2 = Some((js.j0, js.j1h));
        }

        // one correlation of a grid plane with the CF patch
        let correlate = |grid_plane: usize, ipol: usize| -> Complex64 {
            let plane = (grid_plane * a.n_grid_pol + ipol) * a.n_grid_x * a.n_grid_y;
            let mut acc = Complex64::new(0.0, 0.0);
            for row in 0..span_y {
                let sy = row as i64 - sup_y as i64;
                let gy = (loc_y as i64 + sy) as usize;
                let row_base = plane + gy * a.n_grid_x + loc_x;
                let cells = &a.grid[row_base - sup_x..=row_base + sup_x];
                let cf_row = &patch[row * span_x..row * span_x + span_x];
                for (cell, c) in cells.iter().zip(cf_row) {
                    acc += Complex64::new(cell.re as f64, cell.im as f64)
                        * Complex64::new(c.re as f64, c.im as f64);
                }
            }
            acc
        };

        let mut stokes_vis = vec![Complex64::new(0.0, 0.0); a.n_pol];
        let mut corr_vis = Mat2::zero();
        if per_chan {
            // `degrid_convert` is linear in the Stokes vector (it selects entries, adds
            // them and multiplies by the constants +-1, +-i), and so is the Jones product
            // j0 M j1h, so sum_b w_b J(convert(S_b)) == J(convert(sum_b w_b S_b)): the
            // per-channel weighted sum can be taken over the finished basis matrices.
            for (ib, m) in basis_mats.iter_mut().enumerate() {
                for (ipol, sv) in stokes_vis.iter_mut().enumerate() {
                    *sv = correlate(ib, ipol);
                }
                *m = Mat2(degrid_convert(a.out_stokes, a.corr_format, &stokes_vis));
                if let Some((j0, j1h)) = &jones2 {
                    *m = j0.times(m).times(j1h);
                }
            }
        } else {
            for (ipol, sv) in stokes_vis.iter_mut().enumerate() {
                *sv = match a.basis {
                    None => correlate(grid_chan, ipol),
                    Some(b) => {
                        // the band's grid is sum_b w_b G_b, so its correlation with the CF is
                        // sum_b w_b (G_b x CF): n_basis correlations, weighted
                        let w = &b.weights[grid_chan * b.n_basis..(grid_chan + 1) * b.n_basis];
                        let mut acc = Complex64::new(0.0, 0.0);
                        for (ib, &wb) in w.iter().enumerate() {
                            acc += correlate(ib, ipol) * wb;
                        }
                        acc
                    }
                };
            }

            // inverse Stokes conversion
            corr_vis = Mat2(degrid_convert(a.out_stokes, a.corr_format, &stokes_vis));

            if let Some((j0, j1h)) = &jones2 {
                corr_vis = j0.times(&corr_vis).times(j1h);
            }
        }

        // decorrelation factor at the block's middle row
        let mid_row = valid_rows[valid_rows.len() / 2];
        let decorr_factor = decorr.get(freq_mean, mid_row);

        for &irow in &valid_rows {
            let (u, v, w) = (
                a.uvw[3 * irow],
                a.uvw[3 * irow + 1],
                a.uvw[3 * irow + 2],
            );
            let angle = 2.0 * PI * (u * a.l0 + v * a.m0 + w * n0) / C_LIGHT;
            corr_calc.reset();

            // one row lock around the whole channel loop
            let _guard = locker.as_ref().map(|l| l.acquire(irow));

            for vis_chan in ch_start..ch_end {
                if let (true, Some(b)) = (per_chan, a.basis) {
                    // this channel's own spectrum: sum_b w[vis_chan, b] M_b
                    let w = &b.weights[vis_chan * b.n_basis..(vis_chan + 1) * b.n_basis];
                    let mut m = [Complex64::new(0.0, 0.0); 4];
                    for (mb, &wb) in basis_mats.iter().zip(w) {
                        for (x, y) in m.iter_mut().zip(mb.0.iter()) {
                            *x += *y * wb;
                        }
                    }
                    corr_vis = Mat2(m);
                }
                if jones_mode == 1 {
                    js.as_mut().unwrap().update_jones(
                        irow,
                        vis_chan,
                        &[u, v, w],
                        false,
                        false,
                    )?;
                }
                let mut corr = corr_calc.corr(a.freqs, vis_chan, angle);
                corr *= Complex64::new(decorr_factor, 0.0);

                let vis_buff: [Complex64; 4] = if jones_mode == 1 {
                    let jsr = js.as_ref().unwrap();
                    let m = jsr.j0.times(&corr_vis);
                    let mut vb = m.times(&jsr.j1h);
                    vb.scale(corr);
                    vb.0
                } else {
                    let mut vb = corr_vis;
                    vb.scale(corr);
                    vb.0
                };

                let off = (irow * a.n_chan + vis_chan) * a.n_corr;
                // subtractVis<n>: pads/extracts the first slots -- for
                // n_corr==2 the diagonal slots 0 and 3 are subtracted. The
                // C++ subtracts in double precision and rounds once on
                // store (fcmplx -= dcmplx); mirror that here.
                let nsub = a.n_corr.min(4);
                for k in 0..nsub {
                    let slot = if a.n_corr == 2 && k == 1 { 3 } else { k };
                    let cur = a.vis.get(off + k);
                    let d = Complex64::new(cur.re as f64, cur.im as f64) - vis_buff[slot];
                    a.vis.set(off + k, num_complex::Complex32::new(d.re as f32, d.im as f32));
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stokes::{CorrFormat, OutStokes};
    use crate::testutil::*;
    use num_complex::Complex32;

    /// Degrade once into `vis`, with no row locks.
    fn run_degrid(f: &KernelFixture, cf: &CfSet, cfc: &CfSet, grid: &[Complex32],
                  vis: &mut [Complex32], mapping: &[i32]) -> Result<(), String> {
        let cf_refs = cf.refs();
        let cfc_refs = cfc.refs();
        let mut args = f.degrid_args(&cf_refs, &cfc_refs, &cf.sides, &cfc.sides,
                                     grid, vis, mapping);
        degridder(&mut args, None)
    }

    #[test]
    fn a_single_grid_pixel_subtracts_a_computed_value() {
        let f = KernelFixture::centre(1, 1);
        let cf = CfSet::one(f.cf_side(), 1.0, 0.0);
        let cfc = CfSet::one(f.cf_side(), 1.0, 0.0);

        // grid cell (1, 1) with CF 1 -> predicted I = 1 + 1i on the diagonal
        let grid = centre_delta(&f, 1.0, 1.0);
        let mut vis = vec![
            Complex32::new(5.0, 2.0),
            Complex32::new(0.0, 0.0),
            Complex32::new(0.0, 0.0),
            Complex32::new(7.0, 3.0),
        ];
        let mapping = build_mapping(1, 1, 1);
        run_degrid(&f, &cf, &cfc, &grid, &mut vis, &mapping).expect("degridder");
        assert_eq!(vis[0], Complex32::new(4.0, 1.0));
        assert_eq!(vis[1], Complex32::new(0.0, 0.0));
        assert_eq!(vis[2], Complex32::new(0.0, 0.0));
        assert_eq!(vis[3], Complex32::new(6.0, 2.0));
    }

    /// #171: the degridder's frequency for a block is the gridder's.  Predict a
    /// unit delta with time decorrelation through two blocks of different
    /// frequency and check each channel is scaled by the factor the *gridder*
    /// uses for the same block (`Decorrelation::get` at `block_mean_freq`).
    #[test]
    fn the_degridders_block_frequency_is_the_gridders() {
        let mut f = KernelFixture::centre(1, 4);
        f.freqs = vec![1.0e9, 1.1e9, 1.8e9, 1.9e9];
        let cf = CfSet::one(f.cf_side(), 1.0, 0.0);
        let cfc = CfSet::one(f.cf_side(), 1.0, 0.0);
        let grid = centre_delta(&f, 1.0, 0.0);
        let mapping = mapping_from_blocks(&[(0, 2, vec![0]), (2, 4, vec![0])]);
        let uvw_dt = [0.1, 0.0, 0.0];
        let smear = (&uvw_dt[..], 8.0, 0.0, true, false, 0.05, 0.0);
        let mut vis = vec![Complex32::new(0.0, 0.0); f.vis_len()];
        {
            let cf_refs = cf.refs();
            let cfc_refs = cfc.refs();
            let mut args = f.degrid_args(&cf_refs, &cfc_refs, &cf.sides, &cfc.sides,
                                         &grid, &mut vis, &mapping);
            args.l_smearing = Some(smear);
            degridder(&mut args, None).expect("degridder");
        }
        let d = crate::corr::Decorrelation::new(Some(smear), &f.uvw);
        let d_lo = d.get(crate::corr::block_mean_freq(&f.freqs, 0, 2), 0);
        let d_hi = d.get(crate::corr::block_mean_freq(&f.freqs, 2, 4), 0);
        assert!(d_lo - d_hi > 0.03);
        for (ch, d_block) in [(0, d_lo), (1, d_lo), (2, d_hi), (3, d_hi)] {
            let want = Complex32::new((0.0 - d_block) as f32, 0.0);
            assert_eq!(vis[ch * 4], want, "channel {}", ch);
            assert_eq!(vis[ch * 4 + 3], want, "channel {}", ch);
        }
    }

    #[test]
    fn a_unit_delta_degrids_to_the_diagonal_and_multiplies_the_cf() {
        // Every grid cell the degridder reads is multiplied by the CF, exactly as
        // the gridder's deposit was.  This is the direct, hand-computable version
        // of the CF-convention claim; the full round trip (model * cf^2) is the
        // separate test below.
        let f = KernelFixture::centre(1, 1);
        let cf = CfSet::one(f.cf_side(), 0.5, 0.0);
        let cfc = CfSet::one(f.cf_side(), 0.5, 0.0);
        let grid = centre_delta(&f, 1.0, 0.0);
        let mut vis = vec![Complex32::new(0.0, 0.0); 4];
        let mapping = build_mapping(1, 1, 1);
        run_degrid(&f, &cf, &cfc, &grid, &mut vis, &mapping).expect("degridder");
        // predicted I = cell * cf = 0.5, subtracted from both diagonals
        assert_eq!(vis[0], Complex32::new(-0.5, 0.0));
        assert_eq!(vis[3], Complex32::new(-0.5, 0.0));
    }

    #[test]
    fn n_corr_2_subtracts_only_the_diagonal_slots() {
        // Linear2/I: the predicted I lands on slots 0 and 3 only -- slot 1 of a
        // two-correlation visibility is the *second diagonal* (YY), not a cross term.
        let mut f = KernelFixture::centre(1, 1);
        f.n_corr = 2;
        f.corr_format = CorrFormat::Linear2;
        f.out_stokes = OutStokes::I;
        let cf = CfSet::one(f.cf_side(), 1.0, 0.0);
        let cfc = CfSet::one(f.cf_side(), 1.0, 0.0);
        let grid = centre_delta(&f, 1.0, 0.0);
        let mut vis = vec![Complex32::new(5.0, 0.0), Complex32::new(9.0, 0.0)];
        let mapping = build_mapping(1, 1, 1);
        run_degrid(&f, &cf, &cfc, &grid, &mut vis, &mapping).expect("degridder");
        assert_eq!(vis[0], Complex32::new(4.0, 0.0));
        assert_eq!(vis[1], Complex32::new(8.0, 0.0));
    }

    #[test]
    fn n_corr_1_subtracts_the_single_slot() {
        let mut f = KernelFixture::centre(1, 1);
        f.n_corr = 1;
        f.corr_format = CorrFormat::Single;
        f.out_stokes = OutStokes::I;
        let cf = CfSet::one(f.cf_side(), 1.0, 0.0);
        let cfc = CfSet::one(f.cf_side(), 1.0, 0.0);
        let grid = centre_delta(&f, 1.0, 0.0);
        let mut vis = vec![Complex32::new(5.0, 0.0)];
        let mapping = build_mapping(1, 1, 1);
        run_degrid(&f, &cf, &cfc, &grid, &mut vis, &mapping).expect("degridder");
        assert_eq!(vis[0], Complex32::new(4.0, 0.0));
    }

    #[test]
    fn blocks_with_out_of_range_channels_are_skipped_unchanged() {
        let f = KernelFixture::centre(1, 1);
        let cf = CfSet::one(f.cf_side(), 1.0, 0.0);
        let cfc = CfSet::one(f.cf_side(), 1.0, 0.0);
        let grid = centre_delta(&f, 1.0, 0.0);
        let start = vec![Complex32::new(1.0, 1.0); f.vis_len()];
        let mut vis = start.clone();
        let mapping = mapping_from_blocks(&[(1, 2, vec![0])]); // ch_start >= n_chan
        run_degrid(&f, &cf, &cfc, &grid, &mut vis, &mapping).expect("degridder");
        assert_eq!(vis, start, "an out-of-range channel block must leave vis untouched");
    }

    #[test]
    fn out_of_range_and_valid_rows_mix_correctly() {
        let f = KernelFixture::centre(2, 1);
        let cf = CfSet::one(f.cf_side(), 1.0, 0.0);
        let cfc = CfSet::one(f.cf_side(), 1.0, 0.0);
        let grid = centre_delta(&f, 1.0, 0.0);
        // one real row (0) plus an absurd row word: only row 0 may be subtracted
        let mapping = mapping_from_blocks(&[(0, 1, vec![0, 99999])]);
        let mut vis = vec![
            Complex32::new(3.0, 0.0), Complex32::new(0.0, 0.0),
            Complex32::new(0.0, 0.0), Complex32::new(3.0, 0.0), // row 0
            Complex32::new(3.0, 0.0), Complex32::new(0.0, 0.0),
            Complex32::new(0.0, 0.0), Complex32::new(3.0, 0.0), // row 1
        ];
        run_degrid(&f, &cf, &cfc, &grid, &mut vis, &mapping).expect("degridder");
        // row 0 loses its I (= 1); row 1 is untouched
        assert_eq!(vis[0], Complex32::new(2.0, 0.0));
        assert_eq!(vis[3], Complex32::new(2.0, 0.0));
        assert_eq!(vis[4], Complex32::new(3.0, 0.0));
        assert_eq!(vis[7], Complex32::new(3.0, 0.0));
    }

    #[test]
    fn a_wplane_out_of_range_skips_the_block() {
        let mut f = KernelFixture::centre(1, 1);
        f.n_wplanes = 2.0;
        f.uvw[2] = 1.0e5; // wmean huge -> iwplane >= n_wplanes
        let cf = CfSet::one(f.cf_side(), 1.0, 0.0);
        let cfc = CfSet::one(f.cf_side(), 1.0, 0.0);
        let grid = centre_delta(&f, 1.0, 0.0);
        let start = vec![Complex32::new(1.0, 1.0); f.vis_len()];
        let mut vis = start.clone();
        let mapping = build_mapping(1, 1, 1);
        run_degrid(&f, &cf, &cfc, &grid, &mut vis, &mapping).expect("degridder");
        assert_eq!(vis, start);
    }

    #[test]
    fn a_grid_position_outside_the_grid_skips_the_block() {
        let mut f = KernelFixture::centre(1, 1);
        f.uvw[0] = 1.0e9; // u huge -> the block position leaves the grid
        let cf = CfSet::one(f.cf_side(), 1.0, 0.0);
        let cfc = CfSet::one(f.cf_side(), 1.0, 0.0);
        let grid = centre_delta(&f, 1.0, 0.0);
        let start = vec![Complex32::new(1.0, 1.0); f.vis_len()];
        let mut vis = start.clone();
        let mapping = build_mapping(1, 1, 1);
        run_degrid(&f, &cf, &cfc, &grid, &mut vis, &mapping).expect("degridder");
        assert_eq!(vis, start);
    }

    // ---- killMS#70: spectral-basis mode ------------------------------------------------

    /// Basis-mode degrid of `nb` random basis planes with random per-band weights equals the
    /// degrid of the materialised band grids (sum_b w[c][b] G_b), band by band, for 1, 2 and
    /// 4 polarisations (I; XX/YY; full), several bands and a CF of support 3.
    fn basis_equals_band_grids(nb: usize, n_bands: usize, n_grid_pol: usize, out: OutStokes, corr: CorrFormat, n_corr: usize) {
        let mut seed = 12345u64 + (nb * 100 + n_bands * 10 + n_grid_pol) as u64;
        let n_chan = n_bands * 2; // two channels per band
        let mut f = KernelFixture::centre(3, n_chan);
        f.n_corr = n_corr;
        f.corr_format = corr;
        f.out_stokes = out;
        f.n_grid_pol = n_grid_pol;
        f.support = 3;
        // distinct uvw per row so different cells and fractional offsets are hit
        f.uvw = (0..f.n_rows * 3).map(|i| (i as f64 * 37.0 + 11.0) % 200.0 - 100.0).collect();
        f.uvw.iter_mut().skip(2).step_by(3).for_each(|w| *w = 0.0);
        f.incr_u = 2.0e-8;
        f.incr_v = 2.0e-8;
        f.chan_mapping = (0..n_chan).map(|c| (c / 2) as i32).collect();
        let plane = f.n_grid_pol * f.n_grid_x * f.n_grid_y;
        let basis_grid: Vec<Complex32> = (0..nb * plane)
            .map(|_| Complex32::new(lcg(&mut seed), lcg(&mut seed)))
            .collect();
        let weights: Vec<f64> = (0..n_bands * nb).map(|_| lcg(&mut seed) as f64 * 3.0).collect();
        // one block per (row, band): channels 2c..2c+2
        let blocks: Vec<(usize, usize, Vec<i32>)> = (0..n_bands)
            .map(|c| (2 * c, 2 * c + 2, (0..f.n_rows as i32).collect()))
            .collect();
        let mapping = mapping_from_blocks(&blocks);
        let cf = CfSet::one(f.cf_side(), 0.5, 0.25);
        let cfc = CfSet::one(f.cf_side(), 0.5, -0.25);
        let (cf_refs, cfc_refs) = (cf.refs(), cfc.refs());

        // band-grid reference: the grid for band c materialised as sum_b w G_b, rounded to f32
        let mut band_grid = vec![Complex32::new(0.0, 0.0); n_bands * plane];
        for c in 0..n_bands {
            for i in 0..plane {
                let (mut re, mut im) = (0.0f64, 0.0f64);
                for b in 0..nb {
                    let g = basis_grid[b * plane + i];
                    re += weights[c * nb + b] * g.re as f64;
                    im += weights[c * nb + b] * g.im as f64;
                }
                band_grid[c * plane + i] = Complex32::new(re as f32, im as f32);
            }
        }
        let start = vec![Complex32::new(0.0, 0.0); f.vis_len()];
        let mut vis_band = start.clone();
        {
            let mut fb = f.clone();
            fb.n_grid_chan = n_bands;
            let mut args = fb.degrid_args(&cf_refs, &cfc_refs, &cf.sides, &cfc.sides,
                                          &band_grid, &mut vis_band, &mapping);
            degridder(&mut args, None).expect("band degrid");
        }
        let mut vis_basis = start.clone();
        {
            let mut fb = f.clone();
            fb.n_grid_chan = nb;
            let mut args = fb.degrid_args(&cf_refs, &cfc_refs, &cf.sides, &cfc.sides,
                                          &basis_grid, &mut vis_basis, &mapping);
            args.basis = Some(BasisWeights { weights: &weights, n_basis: nb, per_chan: false });
            degridder(&mut args, None).expect("basis degrid");
        }
        let scale = vis_band.iter().map(|v| v.norm()).fold(0.0f32, f32::max);
        assert!(scale > 1e-3, "the reference is all zero: the test would prove nothing");
        let worst = vis_band.iter().zip(&vis_basis).map(|(a, b)| (a - b).norm()).fold(0.0f32, f32::max);
        assert!(worst <= 1e-5 * scale,
                "nb={} bands={} pols={}: basis vs band max |diff| {} of scale {}",
                nb, n_bands, n_grid_pol, worst, scale);
    }

    #[test]
    fn basis_degrid_equals_the_materialised_band_grid_for_one_to_four_bases() {
        for nb in 1..=4 {
            for n_bands in [1usize, 3, 5] {
                basis_equals_band_grids(nb, n_bands, 1, OutStokes::I, CorrFormat::Linear4, 4);
            }
        }
    }

    #[test]
    fn basis_degrid_equals_the_band_grid_with_several_polarisations() {
        for nb in [1usize, 3] {
            basis_equals_band_grids(nb, 4, 2, OutStokes::IQ, CorrFormat::Linear2, 2);
            basis_equals_band_grids(nb, 4, 4, OutStokes::IQUV, CorrFormat::Linear4, 4);
        }
    }

    #[test]
    fn basis_mode_refuses_weights_that_do_not_match_the_grid() {
        let mut f = KernelFixture::centre(1, 1);
        f.n_grid_chan = 2;
        let cf = CfSet::one(f.cf_side(), 1.0, 0.0);
        let cfc = CfSet::one(f.cf_side(), 1.0, 0.0);
        let grid = vec![Complex32::new(1.0, 0.0); f.grid_len()];
        let mut vis = vec![Complex32::new(0.0, 0.0); f.vis_len()];
        let mapping = build_mapping(1, 1, 1);
        let (cf_refs, cfc_refs) = (cf.refs(), cfc.refs());
        let w = [1.0f64, 1.0, 1.0]; // 3 weights cannot be rows of 2
        let mut args = f.degrid_args(&cf_refs, &cfc_refs, &cf.sides, &cfc.sides, &grid, &mut vis, &mapping);
        args.basis = Some(BasisWeights { weights: &w, n_basis: 2, per_chan: false });
        let e = degridder(&mut args, None).unwrap_err();
        assert!(e.contains("basis mode"), "unhelpful error: {}", e);
    }

    /// A band beyond the weights' rows is skipped like a grid channel beyond the grid's.
    #[test]
    fn basis_mode_skips_a_band_the_weights_do_not_have() {
        let mut f = KernelFixture::centre(1, 1);
        f.chan_mapping = vec![1];
        let cf = CfSet::one(f.cf_side(), 1.0, 0.0);
        let cfc = CfSet::one(f.cf_side(), 1.0, 0.0);
        let grid = centre_delta(&f, 1.0, 0.0);
        let start = vec![Complex32::new(1.0, 1.0); f.vis_len()];
        let mut vis = start.clone();
        let mapping = build_mapping(1, 1, 1);
        let (cf_refs, cfc_refs) = (cf.refs(), cfc.refs());
        let w = [1.0f64];
        let mut args = f.degrid_args(&cf_refs, &cfc_refs, &cf.sides, &cfc.sides, &grid, &mut vis, &mapping);
        args.basis = Some(BasisWeights { weights: &w, n_basis: 1, per_chan: false });
        degridder(&mut args, None).expect("degridder");
        assert_eq!(vis, start);
    }

    // ---- meerkat_imaging#52: per-channel basis weights ----------------------------------

    /// Everything one per-channel comparison needs, built once: a basis grid, a CF, distinct
    /// uvw per row, and (for the Jones cases) a random killMS gain set that differs per channel.
    struct PerChanCase {
        f: KernelFixture,
        nb: usize,
        basis_grid: Vec<Complex32>,
        cf: CfSet,
        cfc: CfSet,
        mapping: Vec<i32>,
        gains: Vec<Complex32>,
        chan_map: Vec<i32>,
    }

    impl PerChanCase {
        fn new(nb: usize, n_chan: usize, blocks: &[(usize, usize, Vec<i32>)]) -> PerChanCase {
            let mut seed = 777u64 + (nb * 31 + n_chan) as u64;
            let mut f = KernelFixture::centre(3, n_chan);
            f.n_corr = 4;
            f.corr_format = CorrFormat::Linear4;
            f.out_stokes = OutStokes::IQUV;
            f.n_grid_pol = 4;
            f.support = 3;
            f.uvw = (0..f.n_rows * 3).map(|i| (i as f64 * 37.0 + 11.0) % 200.0 - 100.0).collect();
            f.uvw.iter_mut().skip(2).step_by(3).for_each(|w| *w = 0.0);
            f.incr_u = 2.0e-8;
            f.incr_v = 2.0e-8;
            f.chan_mapping = vec![0; n_chan];
            let plane = f.n_grid_pol * f.n_grid_x * f.n_grid_y;
            let basis_grid = (0..nb * plane)
                .map(|_| Complex32::new(lcg(&mut seed), lcg(&mut seed)))
                .collect();
            let cf = CfSet::one(f.cf_side(), 0.5, 0.25);
            let cfc = CfSet::one(f.cf_side(), 0.5, -0.25);
            // (t=1, dir=1, ant=2, chan, 4): a different gain matrix for every channel
            let gains = (0..2 * n_chan * 4)
                .map(|_| Complex32::new(1.0 + 0.5 * lcg(&mut seed), 0.5 * lcg(&mut seed)))
                .collect();
            let chan_map = (0..n_chan as i32).collect();
            PerChanCase { f, nb, basis_grid, cf, cfc, mapping: mapping_from_blocks(blocks), gains, chan_map }
        }

        fn weights(&self, rows: usize, seed: u64) -> Vec<f64> {
            let mut s = seed;
            (0..rows * self.nb).map(|_| lcg(&mut s) as f64 * 3.0).collect()
        }

        /// One degrid of the basis grid with `basis`, `jones_mode` 0 = none, 1/2 = the gains.
        fn run(&self, basis: BasisWeights<'_>, chan_mapping: &[i32], jones_mode: i32)
            -> Result<Vec<Complex32>, String> {
            let (cf_refs, cfc_refs) = (self.cf.refs(), self.cfc.refs());
            let mut fb = self.f.clone();
            fb.n_grid_chan = self.nb;
            let mut vis = vec![Complex32::new(0.0, 0.0); fb.vis_len()];
            let n_chan = fb.n_chan;
            let (a0, a1) = (vec![0i32; fb.n_rows], vec![1i32; fb.n_rows]);
            let (mut sj, mut sjc) = (vec![0.0f64; 2], vec![0.0f64; 2 * n_chan]);
            {
                let mut args = fb.degrid_args(&cf_refs, &cfc_refs, &self.cf.sides, &self.cfc.sides,
                                              &self.basis_grid, &mut vis, &self.mapping);
                args.basis = Some(basis);
                args.chan_mapping = chan_mapping;
                let jones = (jones_mode != 0).then(|| JonesParams {
                    kms: Some(crate::jones::JonesSet {
                        matrices: &self.gains,
                        nt: 1,
                        nd: 1,
                        na: 2,
                        nch: n_chan,
                        time_map: None,
                        chan_map: &self.chan_map,
                        chan_frac: None,
                        i_dir: 0,
                    }),
                    beam: None,
                    a0: &a0,
                    a1: &a1,
                    coefs: &[],
                    mode_interpolation: 0,
                    bda_jones_mode: jones_mode,
                    apply_amp: true,
                    apply_phase: true,
                    do_scale_jones: false,
                    calib_error: 0.0,
                    re_weight_snr: 0.0,
                    alpha_reg: None,
                    sum_jones: &mut sj,
                    sum_jones_chan: &mut sjc,
                    wave_length_mean: 0.21,
                });
                degridder(&mut args, jones)?;
            }
            Ok(vis)
        }
    }

    pub fn worst_rel(a: &[Complex32], b: &[Complex32]) -> f32 {
        let scale = a.iter().map(|v| v.norm()).fold(0.0f32, f32::max);
        assert!(scale > 1e-3, "the reference is all zero: the test would prove nothing");
        a.iter().zip(b).map(|(x, y)| (x - y).norm()).fold(0.0f32, f32::max) / scale
    }

    /// Several channels per block, two block shapes (even, and uneven with a one-channel block).
    pub fn per_chan_blocks() -> Vec<Vec<(usize, usize, Vec<i32>)>> {
        let all = vec![0, 1, 2];
        vec![
            vec![(0, 3, all.clone()), (3, 6, all.clone())],
            vec![(0, 1, all.clone()), (1, 6, vec![0, 2]), (1, 6, vec![1])],
        ]
    }

    /// (a) every weight row equal to row r of a band table == band mode with all channels in band r
    #[test]
    pub fn per_chan_with_equal_rows_equals_band_mode() {
        let (nb, n_chan, n_bands) = (3usize, 6usize, 4usize);
        for blocks in per_chan_blocks() {
            let case = PerChanCase::new(nb, n_chan, &blocks);
            let table = case.weights(n_bands, 9);
            for r in 0..n_bands {
                let band = case
                    .run(BasisWeights { weights: &table, n_basis: nb, per_chan: false },
                         &vec![r as i32; n_chan], 0)
                    .expect("band");
                let rows: Vec<f64> = (0..n_chan).flat_map(|_| table[r * nb..(r + 1) * nb].to_vec()).collect();
                let pc = case
                    .run(BasisWeights { weights: &rows, n_basis: nb, per_chan: true }, &vec![0; n_chan], 0)
                    .expect("per chan");
                let w = worst_rel(&band, &pc);
                assert!(w <= 1e-6, "band {}: per-chan vs band mode relative diff {}", r, w);
            }
        }
    }

    /// (b), (c): distinct weights per channel inside multi-channel BDA blocks; the per-channel
    /// result for channel c is the band-mode result with every band row = w[c], taken at
    /// channel c -- with no Jones, per-visibility Jones (1) and per-block mean Jones (2).
    pub fn per_chan_matches_band_mode_channel_by_channel(jones_mode: i32) {
        let (nb, n_chan) = (3usize, 6usize);
        for blocks in per_chan_blocks() {
            let case = PerChanCase::new(nb, n_chan, &blocks);
            let w = case.weights(n_chan, 4242);
            let pc = case
                .run(BasisWeights { weights: &w, n_basis: nb, per_chan: true }, &vec![0; n_chan], jones_mode)
                .expect("per chan");
            if jones_mode != 0 {
                let plain = case
                    .run(BasisWeights { weights: &w, n_basis: nb, per_chan: true }, &vec![0; n_chan], 0)
                    .expect("per chan, no jones");
                assert!(worst_rel(&plain, &pc) > 1e-2, "the Jones gains changed nothing: the test proves nothing");
            }
            let n_corr = case.f.n_corr;
            let mut compared = 0;
            for c in 0..n_chan {
                let table: Vec<f64> = (0..2).flat_map(|_| w[c * nb..(c + 1) * nb].to_vec()).collect();
                let band = case
                    .run(BasisWeights { weights: &table, n_basis: nb, per_chan: false },
                         &vec![1; n_chan], jones_mode)
                    .expect("band");
                let pick = |v: &[Complex32]| -> Vec<Complex32> {
                    (0..case.f.n_rows)
                        .flat_map(|r| v[(r * n_chan + c) * n_corr..(r * n_chan + c + 1) * n_corr].to_vec())
                        .collect()
                };
                let worst = worst_rel(&pick(&band), &pick(&pc));
                assert!(worst <= 1e-6, "jones {} channel {}: relative diff {}", jones_mode, c, worst);
                compared += 1;
            }
            assert_eq!(compared, n_chan);
        }
    }

    #[test]
    pub fn per_chan_is_exact_per_channel_inside_multichannel_blocks() {
        per_chan_matches_band_mode_channel_by_channel(0);
    }

    #[test]
    pub fn per_chan_is_exact_per_channel_with_per_visibility_jones() {
        per_chan_matches_band_mode_channel_by_channel(1);
    }

    #[test]
    pub fn per_chan_is_exact_per_channel_with_block_mean_jones() {
        per_chan_matches_band_mode_channel_by_channel(2);
    }

    /// The weights differ per channel, so the result must too (guards against a kernel
    /// that quietly used one row for the whole block).
    #[test]
    pub fn per_chan_weights_change_the_prediction_across_a_block() {
        let blocks = &per_chan_blocks()[0];
        let case = PerChanCase::new(2, 6, blocks);
        let w = case.weights(6, 5);
        let pc = case
            .run(BasisWeights { weights: &w, n_basis: 2, per_chan: true }, &[0; 6], 0)
            .unwrap();
        let n_corr = case.f.n_corr;
        assert_ne!(pc[0..n_corr], pc[n_corr..2 * n_corr]);
    }

    /// (d) the weights must be exactly (n_chan, n_basis)
    #[test]
    pub fn per_chan_refuses_weights_of_the_wrong_length() {
        let blocks = &per_chan_blocks()[0];
        let case = PerChanCase::new(2, 6, blocks);
        for rows in [5usize, 7, 1] {
            let w = case.weights(rows, 1);
            let e = case
                .run(BasisWeights { weights: &w, n_basis: 2, per_chan: true }, &[0; 6], 0)
                .unwrap_err();
            assert!(e.contains("per channel"), "unhelpful error: {}", e);
        }
    }

    /// In per-channel mode `chan_mapping` only gates the block: negative skips it, and a value
    /// beyond the number of weight rows no longer does.
    #[test]
    pub fn per_chan_chan_mapping_only_gates_the_block() {
        let blocks = &per_chan_blocks()[0];
        let case = PerChanCase::new(2, 6, blocks);
        let w = case.weights(6, 3);
        let b = || BasisWeights { weights: &w, n_basis: 2, per_chan: true };
        let base = case.run(b(), &[0; 6], 0).unwrap();
        let big = case.run(b(), &[99; 6], 0).unwrap();
        assert_eq!(base, big);
        let skip = case.run(b(), &[-1, -1, -1, 0, 0, 0], 0).unwrap();
        let n_corr = case.f.n_corr;
        for r in 0..3 {
            for c in 0..6 {
                let o = (r * 6 + c) * n_corr;
                if c < 3 {
                    assert!(skip[o..o + n_corr].iter().all(|v| v.norm() == 0.0));
                } else {
                    assert_eq!(skip[o..o + n_corr], base[o..o + n_corr]);
                }
            }
        }
    }

    // ---- row locks: the caller's, asked for once per call and once per row ------------------

    /// A locker that records the rows it was asked for.
    #[derive(Default)]
    struct Recorder(std::cell::RefCell<Vec<usize>>);

    impl RowLocker for Recorder {
        type Guard<'a> = ()
        where
            Self: 'a;

        fn acquire(&self, irow: usize) {
            self.0.borrow_mut().push(irow);
        }
    }

    fn random_fixture(n_rows: usize, n_chan: usize, seed: u64) -> (KernelFixture, CfSet, CfSet, Vec<i32>, Vec<Complex32>) {
        let mut f = KernelFixture::centre(n_rows, n_chan);
        f.n_grid_pol = 4;
        f.out_stokes = OutStokes::IQUV;
        f.support = 3;
        // distinct uvw per row, so the rows land on different cells
        f.uvw = (0..f.n_rows * 3).map(|i| (i as f64 * 37.0 + 11.0) % 40.0 - 20.0).collect();
        f.incr_u = 2.0e-8;
        f.incr_v = 2.0e-8;
        let mut seed = seed;
        let grid = (0..f.grid_len()).map(|_| Complex32::new(lcg(&mut seed), lcg(&mut seed))).collect();
        (f, CfSet::one(6, 0.5, 0.25), CfSet::one(6, 0.5, -0.25), build_mapping(n_rows, n_chan, 1), grid)
    }

    /// The lock set is asked for once per call, after the argument checks: an invalid argument
    /// is reported even when the caller has no locks to give, and the caller's own error is
    /// the call's, with nothing written.
    #[test]
    fn the_lock_set_is_asked_for_once_after_the_argument_checks() {
        let (f, cf, cfc, mapping, grid) = random_fixture(1, 1, 3);
        let mut vis = vec![Complex32::new(5.0, 0.0); f.vis_len()];
        let (cf_refs, cfc_refs) = (cf.refs(), cfc.refs());
        {
            let mut args = f.degrid_args(&cf_refs, &cfc_refs, &cf.sides, &cfc.sides, &grid, &mut vis, &mapping);
            let e = degridder_row_locked(&mut args, None, || Err::<Recorder, _>("no locks".to_string())).unwrap_err();
            assert_eq!(e, "no locks");
        }
        assert!(vis.iter().all(|v| *v == Complex32::new(5.0, 0.0)), "a refused call must not write");

        // an invalid argument is reported first, whatever the caller would have said about locks
        let mut bad = f.clone();
        bad.overs = 0;
        let mut vis = vec![Complex32::new(5.0, 0.0); bad.vis_len()];
        let mut args = bad.degrid_args(&cf_refs, &cfc_refs, &cf.sides, &cfc.sides, &grid, &mut vis, &mapping);
        let e = degridder_row_locked(&mut args, None, || Err::<Recorder, _>("no locks".to_string())).unwrap_err();
        assert!(e.contains("OverS"), "the argument check comes first: {}", e);
    }

    /// Under a lock the kernel writes what [`degridder`] writes, bit for bit, and asks for the
    /// lock of every row it writes, each exactly once.
    #[test]
    fn the_locked_entry_is_the_unlocked_one_and_locks_every_row_once() {
        let (f, cf, cfc, mapping, grid) = random_fixture(3, 4, 9);
        let mut unlocked = vec![Complex32::new(0.0, 0.0); f.vis_len()];
        run_degrid(&f, &cf, &cfc, &grid, &mut unlocked, &mapping).expect("unlocked");
        assert!(unlocked.iter().any(|v| v.norm() > 0.0), "nothing was subtracted: the test would prove nothing");

        let locks = Recorder::default();
        let mut locked = vec![Complex32::new(0.0, 0.0); f.vis_len()];
        let (cf_refs, cfc_refs) = (cf.refs(), cfc.refs());
        let mut args = f.degrid_args(&cf_refs, &cfc_refs, &cf.sides, &cfc.sides, &grid, &mut locked, &mapping);
        degridder_row_locked(&mut args, None, || Ok(&locks)).expect("locked");
        assert_eq!(unlocked, locked);
        assert_eq!(*locks.0.borrow(), (0..f.n_rows).collect::<Vec<_>>());
    }
}
