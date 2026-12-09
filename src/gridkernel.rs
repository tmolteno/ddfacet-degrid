//! The gridding kernel: a faithful port of DDFacet/Gridder/gridder.h,
//! including the Jones-matrix paths (per-visibility mode 1 and per-block
//! mean mode 2).

use crate::blockmap::BlockMap;
use crate::corr::{block_mean_freq, CorrectionCalculator, Decorrelation};
use crate::jones::{JonesParams, JonesServer, Mat2};
use crate::stokes::{convert, read_padded, CorrFormat, OutStokes};
use num_complex::Complex64;

const C_LIGHT: f64 = 299792458.0;
pub const PI: f64 = std::f64::consts::PI;

/// A grid cell that accumulates a double-precision product with the same
/// rounding as the C++ (`gridPtr[sx] += VisVal * dcmplx(cf)`): the product
/// and the addition happen in f64, and the cell dtype rounds once on store.
pub trait Cell: Copy {
    fn accumulate(&mut self, prod: Complex64);
}

impl Cell for num_complex::Complex32 {
    #[inline]
    fn accumulate(&mut self, prod: Complex64) {
        *self = num_complex::Complex32::new(
            (self.re as f64 + prod.re) as f32,
            (self.im as f64 + prod.im) as f32,
        );
    }
}

impl Cell for Complex64 {
    #[inline]
    fn accumulate(&mut self, prod: Complex64) {
        *self += prod;
    }
}

/// All problem inputs, already extracted from Python objects.
pub struct GridArgs<'a, T: Cell> {
    // grid is (n_grid_chan, n_grid_pol, n_grid_y, n_grid_x), row-major
    pub grid: &'a mut [T],
    pub n_grid_chan: usize,
    pub n_grid_pol: usize,
    pub n_grid_x: usize,
    pub n_grid_y: usize,
    /// visibility rows: n_rows * n_chan * n_corr complex values
    pub vis: &'a [num_complex::Complex32],
    pub n_corr: usize,
    pub n_chan: usize,
    pub uvw: &'a [f64],
    pub flags: &'a [bool],
    pub weights: &'a [f32],
    pub sumwt: &'a mut [f64],
    pub dopsf: bool,
    /// per W plane: (positive-W list, conjugate list)
    pub cfs: &'a [&'a [num_complex::Complex32]],
    pub cfs_conj: &'a [&'a [num_complex::Complex32]],
    /// the CF side (edge length) of each plane, in the same order: the planes
    /// of a list do not all have the same support (issue #15)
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
    /// empty slice disables sparsification; otherwise one flag per block
    pub sparsification: &'a [bool],
    pub chan_mapping: &'a [i32],
    pub l_smearing: Option<crate::corr::LSmearing<&'a [f64]>>,
    pub corr_format: CorrFormat,
    pub out_stokes: OutStokes,
}

#[derive(Debug)]
pub struct GridStats {
    pub blocks_gridded: usize,
    pub blocks_skipped: usize,
}

#[inline]
fn lrint(x: f64) -> i64 {
    // C lrint under the default rounding mode: nearest, ties to even
    x.round_ties_even() as i64
}

pub fn gridder<T: Cell>(
    a: &mut GridArgs<'_, T>,
    jones: Option<JonesParams<'_>>,
) -> Result<GridStats, String> {
    if a.overs < 1 {
        return Err("OverS must be >= 1".to_string());
    }
    // each plane's side must divide into the oversampled patch layout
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
    if a.n_grid_pol == 0 || a.n_grid_chan == 0 {
        return Ok(GridStats { blocks_gridded: 0, blocks_skipped: 0 });
    }

    let n_rows = a.uvw.len() / 3;
    let n0 = (1.0 - a.l0 * a.l0 - a.m0 * a.m0).sqrt() - 1.0;

    // NOTE: both axes scale with nGridX and both offsets use integer-halved
    // extents -- faithful to the C++ (which carries FIXMEs about this);
    // correct for square grids.
    let uvw_scale_u = a.n_grid_x as f64 * a.incr_u;
    let uvw_scale_v = a.n_grid_x as f64 * a.incr_v;
    let offset_x = (a.n_grid_x / 2) as f64;
    let offset_y = (a.n_grid_y / 2) as f64;

    if a.n_chan == 0 {
        return Ok(GridStats { blocks_gridded: 0, blocks_skipped: 0 });
    }

    let decorr = Decorrelation::new(a.l_smearing, a.uvw);

    let map = BlockMap::parse(a.mapping)?;
    if !a.sparsification.is_empty() && a.sparsification.len() != map.n_blocks() {
        return Err(
            "sparsification argument must be an array of length NTotBlocks".to_string(),
        );
    }

    let mut corr_calc = CorrectionCalculator::new(a.chan_equidistant);
    let mut js = jones.map(JonesServer::new);
    let jones_mode = js.as_ref().map(|j| j.bda_jones_mode()).unwrap_or(0);
    // per-block Jones sums; the chan-indexed one is sized to the data
    let mut sum_jones_chan = vec![0.0f64; a.n_chan];
    let mut sum_sq_chan = vec![0.0f64; a.n_chan];

    let mut stats = GridStats { blocks_gridded: 0, blocks_skipped: 0 };

    for (i_block, block) in map.blocks().enumerate() {
        let block = block?;
        let ch_start = block.ch_start;
        let ch_end = block.ch_end;
        if ch_start >= a.n_chan || ch_end > a.n_chan || ch_start >= ch_end {
            stats.blocks_skipped += 1;
            continue;
        }

        if !a.sparsification.is_empty() && !a.sparsification[i_block] {
            stats.blocks_skipped += 1;
            continue;
        }
        if let Some(js) = js.as_mut() {
            js.reset_counter();
        }

        // decorrelation factor at the block's middle row
        let mid = block.rows[block.rows.len() / 2];
        let mid_row = if mid >= 0 && (mid as usize) < n_rows {
            mid as usize
        } else {
            // C++ reads out of bounds here; safe fallback (see corr.rs)
            0
        };
        // evaluated at the block's own mean frequency, as the degridder does (#171);
        // the time-smearing term scales with nu
        let decorr_factor = if mid >= 0 && (mid as usize) < n_rows {
            decorr.get(block_mean_freq(a.freqs, ch_start, ch_end), mid as usize)
        } else {
            1.0
        };

        // the accumulated 4-correlation visibility
        let mut vis = [Complex64::new(0.0, 0.0); 4];
        // PSF mode "measurement": stays at its initial diag(decorr) value
        // unless the Jones mode-1 path precomputes it (have_psf)
        let mut psf_meas = Mat2::diag(Complex64::new(decorr_factor, 0.0));
        let mut have_psf = false;

        let mut this_weight = 0.0f64;
        let mut this_sum_jones = 0.0f64;
        let mut this_sum_sq = 0.0f64;
        for v in sum_jones_chan[ch_start..ch_end].iter_mut() {
            *v = 0.0;
        }
        for v in sum_sq_chan[ch_start..ch_end].iter_mut() {
            *v = 0.0;
        }
        let (mut umean, mut vmean, mut wmean, mut freq_mean) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut n_vis = 0usize;

        for &row in block.rows {
            let irow = row as i64;
            if irow < 0 || irow as usize >= n_rows {
                continue;
            }
            let irow = irow as usize;
            let (u, v, w) = (a.uvw[3 * irow], a.uvw[3 * irow + 1], a.uvw[3 * irow + 2]);
            let angle = -2.0 * PI * (u * a.l0 + v * a.m0 + w * n0) / C_LIGHT;
            corr_calc.reset();
            if let Some(js) = js.as_mut() {
                js.weight_vary_jj = 1.0;
            }
            let uvw_row = [u, v, w];

            for vis_chan in ch_start..ch_end {
                if a.flags[(irow * a.n_chan + vis_chan) * a.n_corr] {
                    continue;
                }
                let corr = if a.dopsf {
                    Complex64::new(1.0, 0.0)
                } else {
                    corr_calc.corr(a.freqs, vis_chan, angle)
                };

                // Jones mode 1: per-visibility Jones; in PSF mode the
                // measurement is precomputed and only refreshed on change
                if jones_mode == 1 {
                    let changed = js
                        .as_mut()
                        .unwrap()
                        .update_jones(irow, vis_chan, &uvw_row, false, true)?;
                    if (changed || !have_psf) && a.dopsf {
                        let jsr = js.as_ref().unwrap();
                        let m = jsr.j0.times(&jsr.j1h);
                        psf_meas = jsr.j0h.times(&m).times(&jsr.j1);
                        psf_meas.scale(Complex64::new(decorr_factor, 0.0));
                        have_psf = true;
                    }
                }

                let mut vis_meas: [Complex64; 4] = if a.dopsf {
                    psf_meas.0
                } else {
                    let off = (irow * a.n_chan + vis_chan) * a.n_corr;
                    let g = |k: usize| {
                        let c = a.vis[off + k];
                        Complex64::new(c.re as f64, c.im as f64)
                    };
                    read_padded(a.corr_format, g)
                };

                let fweight = a.weights[irow * a.n_chan + vis_chan] as f64
                    * js.as_ref().map(|j| j.weight_vary_jj).unwrap_or(1.0);
                let weight = fweight * corr;
                let fweight_decorr = fweight * decorr_factor * decorr_factor;
                this_sum_sq += fweight_decorr;
                sum_sq_chan[vis_chan] += fweight_decorr;

                if jones_mode == 1 {
                    if !a.dopsf {
                        let jsr = js.as_ref().unwrap();
                        let m = Mat2(vis_meas);
                        vis_meas = jsr.j0h.times(&m).times(&jsr.j1).0;
                    }
                    for k in 0..4 {
                        vis[k] += vis_meas[k] * weight;
                    }
                    let bb = js.as_ref().unwrap().bb;
                    this_sum_jones += bb * fweight_decorr;
                    sum_jones_chan[vis_chan] += bb * fweight_decorr;
                } else {
                    for k in 0..4 {
                        vis[k] += vis_meas[k] * weight;
                    }
                }
                this_weight += fweight;

                umean += u + w * a.cu;
                vmean += v + w * a.cv;
                wmean += w;
                freq_mean += a.freqs[vis_chan];
                n_vis += 1;
            }
        }

        if n_vis == 0 {
            stats.blocks_skipped += 1;
            continue;
        }

        umean /= n_vis as f64;
        vmean /= n_vis as f64;
        wmean /= n_vis as f64;
        freq_mean /= n_vis as f64;

        // Jones mode 2: one mean-Jones application per block
        if jones_mode == 2 {
            let js = js.as_mut().unwrap();
            let mid_chan = (ch_start + ch_end) / 2;
            js.update_jones(mid_row, mid_chan, &[umean, vmean, wmean], false, true)?;
            let mut m = Mat2(vis);
            if a.dopsf {
                m = js.j0.times(&m).times(&js.j1h);
            }
            m = js.j0h.times(&m).times(&js.j1);
            vis = m.0;
            this_sum_jones = this_sum_sq * js.bb;
            let bb = js.bb;
            for vis_chan in ch_start..ch_end {
                sum_jones_chan[vis_chan] = sum_sq_chan[vis_chan] * bb;
            }
        }

        let grid_chan = a.chan_mapping[ch_start];
        if grid_chan < 0 || grid_chan as usize >= a.n_grid_chan {
            stats.blocks_skipped += 1;
            continue;
        }
        let grid_chan = grid_chan as usize;

        let stokes_vis = convert(a.corr_format, a.out_stokes, &vis);

        let recip_wvl = freq_mean / C_LIGHT;
        let iwplane = lrint(
            (a.n_wplanes - 1.0) * wmean.abs() * (a.wave_ref_wave * recip_wvl) / a.wmax,
        );
        if iwplane < 0 || iwplane as f64 >= a.n_wplanes {
            stats.blocks_skipped += 1;
            continue;
        }
        let iwplane = iwplane as usize;
        let cf_list = if wmean > 0.0 { a.cfs } else { a.cfs_conj };
        let cf = *cf_list
            .get(iwplane)
            .ok_or_else(|| format!("W plane {} out of range", iwplane))?;

        // per-plane support: the C++ reads nConvX/nConvY off this plane too
        let n_conv = *if wmean > 0.0 { a.cf_sides } else { a.cf_conj_sides }
            .get(iwplane)
            .ok_or_else(|| format!("W plane {} has no CF side", iwplane))?;
        let support_cf = n_conv / a.overs as usize;
        let patch_len = support_cf * support_cf;
        let sup_x = (n_conv / a.overs as usize - 1) / 2;
        let sup_y = sup_x; // square CFs; the parser enforces this

        let pos_x = uvw_scale_u * umean * recip_wvl + offset_x;
        let pos_y = uvw_scale_v * vmean * recip_wvl + offset_y;
        let loc_x = lrint(pos_x);
        let loc_y = lrint(pos_y);
        if (loc_x - sup_x as i64) < 0
            || (loc_x + sup_x as i64) >= a.n_grid_x as i64
            || (loc_y - sup_y as i64) < 0
            || (loc_y + sup_y as i64) >= a.n_grid_y as i64
        {
            stats.blocks_skipped += 1;
            continue;
        }
        let loc_x = loc_x as usize;
        let loc_y = loc_y as usize;

        let off_x = lrint((loc_x as f64 - pos_x) * a.overs as f64) + (n_conv as i64 - 1) / 2;
        let off_y = lrint((loc_y as f64 - pos_y) * a.overs as f64) + (n_conv as i64 - 1) / 2;
        let io = off_y - sup_y as i64 * a.overs;
        let jo = off_x - sup_x as i64 * a.overs;
        if io < 0 || jo < 0 || io >= a.overs || jo >= a.overs {
            // unreachable for |loc-pos| <= 0.5; refuse rather than read wild
            stats.blocks_skipped += 1;
            continue;
        }
        let cfoff = (io * a.overs + jo) as usize * patch_len;
        // the C++ consumes the patch sequentially (*cf0++), so the effective
        // row stride is the support span, not SupportCF -- these differ for
        // even support sizes
        let span_x = 2 * sup_x + 1;
        let span_y = 2 * sup_y + 1;
        if cfoff + span_x * span_y > cf.len() {
            stats.blocks_skipped += 1;
            continue;
        }
        let patch = &cf[cfoff..];

        for (ipol, &vis_val) in stokes_vis.iter().enumerate().take(a.out_stokes.n_pol()) {
            if ipol >= a.n_grid_pol {
                continue;
            }
            let plane = (grid_chan * a.n_grid_pol + ipol) * a.n_grid_x * a.n_grid_y;
            for row in 0..span_y {
                let sy = row as i64 - sup_y as i64;
                let gy = (loc_y as i64 + sy) as usize;
                let row_base = plane + gy * a.n_grid_x + loc_x;
                let cells = &mut a.grid[row_base - sup_x..=row_base + sup_x];
                let cf_row = &patch[row * span_x..row * span_x + span_x];
                for (cell, c) in cells.iter_mut().zip(cf_row) {
                    let prod = vis_val * Complex64::new(c.re as f64, c.im as f64);
                    cell.accumulate(prod);
                }
            }
            a.sumwt[grid_chan * a.n_grid_pol + ipol] += this_weight;
        }

        // Jones normalisation sums: once per block, independently of the
        // number of output Stokes planes (post-Phase-1 C++ semantics)
        if let Some(js) = js.as_mut() {
            let sj = js.sum_jones();
            if grid_chan < sj.len() / 2 {
                sj[grid_chan] += this_sum_jones;
                sj[grid_chan + sj.len() / 2] += this_sum_sq;
            }
            let sjc = js.sum_jones_chan();
            for vis_chan in ch_start..ch_end {
                if vis_chan < sjc.len() / 2 {
                    sjc[vis_chan] += sum_jones_chan[vis_chan];
                    sjc[vis_chan + sjc.len() / 2] += sum_sq_chan[vis_chan];
                }
            }
        }
        stats.blocks_gridded += 1;
    }

    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;
    use num_complex::Complex32;
    use num_complex::Complex64;

    /// One un-flagged visibility of Stokes-I-1 (`XX = YY = 1`).
    fn unit_vis(n_rows: usize, n_chan: usize, n_corr: usize) -> Vec<Complex32> {
        let mut v = vec![Complex32::new(0.0, 0.0); n_rows * n_chan * n_corr];
        for row in 0..n_rows {
            for ch in 0..n_chan {
                let base = (row * n_chan + ch) * n_corr;
                v[base] = Complex32::new(1.0, 0.0); // XX
                v[base + n_corr - 1] = Complex32::new(1.0, 0.0); // YY
            }
        }
        v
    }

    #[allow(clippy::too_many_arguments)] // test fixture: one argument per kernel input
    fn run_grid32(f: &KernelFixture, cf: &mut CfSet, cfc: &mut CfSet, vis: &[Complex32],
                  flags: &[bool], weights: &[f32], sumwt: &mut [f64], dopsf: bool,
                  mapping: &[i32], spars: &[bool]) -> (Vec<Complex32>, GridStats) {
        let cf_refs = cf.refs();
        let cfc_refs = cfc.refs();
        let mut grid = vec![Complex32::new(0.0, 0.0); f.grid_len()];
        // dropped in an inner block so `args`'s borrow of `grid` is released
        // before the grid is returned by value
        let stats = {
            let mut args = f.grid_args(&cf_refs, &cfc_refs, &cf.sides, &cfc.sides,
                                       &mut grid, vis, flags, weights, sumwt, dopsf,
                                       mapping, spars);
            gridder(&mut args, None).expect("gridder")
        };
        (grid, stats)
    }

    #[test]
    fn overs_below_one_is_refused() {
        let f = KernelFixture::centre(1, 1);
        let cf = CfSet::one(f.cf_side(), 1.0, 0.0);
        let cfc = CfSet::one(f.cf_side(), 1.0, 0.0);
        let vis = unit_vis(1, 1, 4);
        let flags = unflagged(1, 1, 4);
        let weights = unit_weights(1, 1);
        let mut sumwt = vec![0.0; 1];
        let mapping = build_mapping(1, 1, 1);
        let mut bad = f.clone();
        bad.overs = 0;
        let cf_refs = cf.refs();
        let cfc_refs = cfc.refs();
        let mut grid = vec![Complex32::new(0.0, 0.0); bad.grid_len()];
        let mut args = bad.grid_args(&cf_refs, &cfc_refs, &cf.sides, &cfc.sides,
                                     &mut grid, &vis, &flags, &weights, &mut sumwt,
                                     false, &mapping, &[]);
        let e = gridder(&mut args, None).unwrap_err();
        assert!(e.contains("OverS"), "unhelpful error: {}", e);
    }

    #[test]
    fn cf_side_not_a_multiple_of_overs_is_refused_by_name() {
        let f = KernelFixture::centre(1, 1);
        let cf = CfSet::one(3, 1.0, 0.0); // side 3 with overs 2
        let cfc = CfSet::one(f.cf_side(), 1.0, 0.0);
        let vis = unit_vis(1, 1, 4);
        let flags = unflagged(1, 1, 4);
        let weights = unit_weights(1, 1);
        let mut sumwt = vec![0.0; 1];
        let mapping = build_mapping(1, 1, 1);
        let cf_refs = cf.refs();
        let cfc_refs = cfc.refs();
        let mut grid = vec![Complex32::new(0.0, 0.0); f.grid_len()];
        let mut args = f.grid_args(&cf_refs, &cfc_refs, &cf.sides, &cfc.sides,
                                   &mut grid, &vis, &flags, &weights, &mut sumwt,
                                   false, &mapping, &[]);
        let e = gridder(&mut args, None).unwrap_err();
        assert!(e.contains("Lcfs") && e.contains("plane 0"), "unhelpful error: {}", e);
    }

    #[test]
    fn sparsification_length_mismatch_is_refused() {
        let f = KernelFixture::centre(1, 1);
        let cf = CfSet::one(f.cf_side(), 1.0, 0.0);
        let cfc = CfSet::one(f.cf_side(), 1.0, 0.0);
        let vis = unit_vis(1, 1, 4);
        let flags = unflagged(1, 1, 4);
        let weights = unit_weights(1, 1);
        let mut sumwt = vec![0.0; 1];
        let mapping = build_mapping(1, 1, 1);
        let cf_refs = cf.refs();
        let cfc_refs = cfc.refs();
        let mut grid = vec![Complex32::new(0.0, 0.0); f.grid_len()];
        let mut args = f.grid_args(&cf_refs, &cfc_refs, &cf.sides, &cfc.sides,
                                   &mut grid, &vis, &flags, &weights, &mut sumwt,
                                   false, &mapping, &[false, true]);
        let e = gridder(&mut args, None).unwrap_err();
        assert!(e.contains("NTotBlocks"), "unhelpful error: {}", e);
    }

    #[test]
    fn a_single_point_visibility_accumulates_the_expected_value() {
        let f = KernelFixture::centre(1, 1);
        let mut cf = CfSet::one(f.cf_side(), 1.0, 0.5);
        let mut cfc = CfSet::one(f.cf_side(), 1.0, 0.5);
        let vis = unit_vis(1, 1, 4);
        let flags = unflagged(1, 1, 4);
        let weights = unit_weights(1, 1);
        let mut sumwt = vec![0.0; f.n_grid_pol];
        let mapping = build_mapping(1, 1, 1);
        let (grid, stats) = run_grid32(&f, &mut cf, &mut cfc, &vis, &flags, &weights,
                                       &mut sumwt, false, &mapping, &[]);
        assert_eq!(stats.blocks_gridded, 1);
        assert_eq!(stats.blocks_skipped, 0);
        // I = (XX+YY)/2 = 1, so the cell at centre accumulates 1 * (1 + 0.5i)
        assert_eq!(grid[f.centre_cell()], Complex32::new(1.0, 0.5),
                   "the kernel must grid the model into the centre cell");
        // and the accumulation includes the visibility weight, per plane
        assert_eq!(sumwt[0], 1.0);
    }

    #[test]
    fn sumwt_is_accumulated_per_plane_even_with_two_grid_planes() {
        let mut f = KernelFixture::centre(1, 1);
        f.n_grid_pol = 2;
        f.out_stokes = crate::stokes::OutStokes::IQUV; // 4 output planes, 4 corr reads
        let cf = CfSet::one(f.cf_side(), 1.0, 0.0);
        let cfc = CfSet::one(f.cf_side(), 1.0, 0.0);
        let vis = unit_vis(1, 1, 4);
        let flags = unflagged(1, 1, 4);
        let weights = unit_weights(1, 1);
        let mut sumwt = vec![0.0; f.n_grid_chan * f.n_grid_pol];
        let mapping = build_mapping(1, 1, 1);
        let cf_refs = cf.refs();
        let cfc_refs = cfc.refs();
        let mut grid = vec![Complex32::new(0.0, 0.0); f.grid_len()];
        let mut args = f.grid_args(&cf_refs, &cfc_refs, &cf.sides, &cfc.sides,
                                   &mut grid, &vis, &flags, &weights, &mut sumwt,
                                   false, &mapping, &[]);
        let stats = gridder(&mut args, None).expect("gridder");
        assert_eq!(stats.blocks_gridded, 1);
        // the weight lands in every output plane slot (grid_chan 0, all pol)
        assert_eq!(sumwt, vec![1.0f64; 2]);
    }

    #[test]
    fn flags_skip_that_visibility_and_the_block_is_counted_skipped() {
        let f = KernelFixture::centre(1, 1);
        let mut cf = CfSet::one(f.cf_side(), 1.0, 0.0);
        let mut cfc = CfSet::one(f.cf_side(), 1.0, 0.0);
        let vis = unit_vis(1, 1, 4);
        let mut flags = unflagged(1, 1, 4);
        flags[0] = true; // flag the only row/channel/corr
        let weights = unit_weights(1, 1);
        let mut sumwt = vec![0.0; 1];
        let mapping = build_mapping(1, 1, 1);
        let (grid, stats) = run_grid32(&f, &mut cf, &mut cfc, &vis, &flags, &weights,
                                       &mut sumwt, false, &mapping, &[]);
        assert_eq!(stats.blocks_gridded, 0);
        assert_eq!(stats.blocks_skipped, 1);
        assert_eq!(sumwt[0], 0.0, "a fully-flagged block must not touch sumwt");
        assert!(grid.iter().all(|c| *c == Complex32::new(0.0, 0.0)));
    }

    #[test]
    fn sparsification_false_skips_and_true_grids() {
        let f = KernelFixture::centre(1, 1);
        let mut cf = CfSet::one(f.cf_side(), 1.0, 0.0);
        let mut cfc = CfSet::one(f.cf_side(), 1.0, 0.0);
        let vis = unit_vis(1, 1, 4);
        let flags = unflagged(1, 1, 4);
        let weights = unit_weights(1, 1);
        let mapping = build_mapping(1, 1, 1);

        let mut sumwt = vec![0.0; 1];
        let (_grid, stats) = run_grid32(&f, &mut cf, &mut cfc, &vis, &flags, &weights,
                                       &mut sumwt, false, &mapping, &[false]);
        assert_eq!(stats.blocks_gridded, 0);
        assert_eq!(stats.blocks_skipped, 1);
        assert_eq!(sumwt[0], 0.0);

        let mut sumwt = vec![0.0; 1];
        let (grid, stats) = run_grid32(&f, &mut cf, &mut cfc, &vis, &flags, &weights,
                                       &mut sumwt, false, &mapping, &[true]);
        assert_eq!(stats.blocks_gridded, 1);
        assert_eq!(stats.blocks_skipped, 0);
        assert_eq!(grid[f.centre_cell()], Complex32::new(1.0, 0.0));
    }

    #[test]
    fn negative_w_selects_the_conjugate_cf_list() {
        // w < 0 accumulates through cfs_conj; w > 0 through cfs.  Give the two
        // lists different values so which one was used is observable.
        let mut f = KernelFixture::centre(1, 1);
        f.n_wplanes = 1.0; // single W plane, iwplane always 0
        let mut cf = CfSet::one(f.cf_side(), 1.0, 0.0);     // positive-W list
        let mut cfc = CfSet::one(f.cf_side(), 0.25, 0.75);  // conjugate list

        for (w, want) in [(5.0, Complex32::new(1.0, 0.0)),
                          (-5.0, Complex32::new(0.25, 0.75))] {
            f.uvw[2] = w;
            let vis = unit_vis(1, 1, 4);
            let flags = unflagged(1, 1, 4);
            let weights = unit_weights(1, 1);
            let mut sumwt = vec![0.0; 1];
            let mapping = build_mapping(1, 1, 1);
            let (grid, stats) = run_grid32(&f, &mut cf, &mut cfc, &vis, &flags, &weights,
                                           &mut sumwt, false, &mapping, &[]);
            assert_eq!(stats.blocks_gridded, 1);
            assert_eq!(grid[f.centre_cell()], want,
                       "w = {} wrote through the wrong CF list", w);
        }
    }

    #[test]
    fn a_block_with_out_of_range_channels_is_counted_skipped() {
        let f = KernelFixture::centre(1, 1);
        let mut cf = CfSet::one(f.cf_side(), 1.0, 0.0);
        let mut cfc = CfSet::one(f.cf_side(), 1.0, 0.0);
        let vis = unit_vis(1, 1, 4);
        let flags = unflagged(1, 1, 4);
        let weights = unit_weights(1, 1);
        let mut sumwt = vec![0.0; 1];
        let mapping = mapping_from_blocks(&[(1, 2, vec![0])]); // chStart >= n_chan
        let (grid, stats) = run_grid32(&f, &mut cf, &mut cfc, &vis, &flags, &weights,
                                       &mut sumwt, false, &mapping, &[]);
        assert_eq!(stats.blocks_gridded, 0);
        assert_eq!(stats.blocks_skipped, 1);
        assert!(grid.iter().all(|c| *c == Complex32::new(0.0, 0.0)));
    }

    #[test]
    fn gridstats_count_flagged_and_out_of_range_blocks() {
        // Three blocks: row 0 grids, row 1 is fully flagged, rows 2-3 carry an
        // out-of-range channel range.  The counting must be exact.
        let f = KernelFixture::centre(4, 1);
        let mut cf = CfSet::one(f.cf_side(), 1.0, 0.0);
        let mut cfc = CfSet::one(f.cf_side(), 1.0, 0.0);
        let vis = unit_vis(4, 1, 4);
        let mut flags = unflagged(4, 1, 4);
        for k in 0..f.n_corr {
            flags[f.n_corr + k] = true; // row 1
        }
        let weights = unit_weights(4, 1);
        let mut sumwt = vec![0.0; 1];
        let mapping = mapping_from_blocks(&[
            (0, 1, vec![0]),      // grids
            (0, 1, vec![1]),      // flagged
            (2, 4, vec![2, 3]),   // ch_end > n_chan
        ]);
        let (_, stats) = run_grid32(&f, &mut cf, &mut cfc, &vis, &flags, &weights,
                                    &mut sumwt, false, &mapping, &[]);
        assert_eq!(stats.blocks_gridded, 1);
        assert_eq!(stats.blocks_skipped, 2);
        assert_eq!(sumwt[0], 1.0, "only the one gridded block contributes weight");
    }

    #[test]
    fn the_grid_position_outside_the_grid_is_skipped_not_a_panic() {
        let mut f = KernelFixture::centre(1, 1);
        // push the accumulated u so far right the grid position leaves the grid
        f.uvw[0] = 1.0e9;
        let mut cf = CfSet::one(f.cf_side(), 1.0, 0.0);
        let mut cfc = CfSet::one(f.cf_side(), 1.0, 0.0);
        let vis = unit_vis(1, 1, 4);
        let flags = unflagged(1, 1, 4);
        let weights = unit_weights(1, 1);
        let mut sumwt = vec![0.0; 1];
        let mapping = build_mapping(1, 1, 1);
        let (_grid, stats) = run_grid32(&f, &mut cf, &mut cfc, &vis, &flags, &weights,
                                       &mut sumwt, false, &mapping, &[]);
        assert_eq!(stats.blocks_gridded, 0);
        assert_eq!(stats.blocks_skipped, 1);
        assert_eq!(sumwt[0], 0.0);
    }

    #[test]
    fn dopsf_mode_is_a_measurement_not_the_data() {
        // In PSF mode the accumulated visibility is the decorrelation-normalised
        // identity, *not* the data -- so a distinctive input vis must not bleed
        // into the grid.
        let f = KernelFixture::centre(1, 1);
        let mut cf = CfSet::one(f.cf_side(), 1.0, 0.0);
        let mut cfc = CfSet::one(f.cf_side(), 1.0, 0.0);
        let mut vis = unit_vis(1, 1, 4);
        vis[0] = Complex32::new(37.0, -11.0); // XX = 37-11i, unrelated to a unit PSF
        let flags = unflagged(1, 1, 4);
        let weights = unit_weights(1, 1);
        let mut sumwt = vec![0.0; 1];
        let mapping = build_mapping(1, 1, 1);
        let (grid, stats) = run_grid32(&f, &mut cf, &mut cfc, &vis, &flags, &weights,
                                       &mut sumwt, true, &mapping, &[]);
        assert_eq!(stats.blocks_gridded, 1);
        // psf_meas = diag(decorr) => I = 1 regardless of the data
        assert_eq!(grid[f.centre_cell()], Complex32::new(1.0, 0.0));
        assert_eq!(sumwt[0], 1.0);
    }

    #[test]
    fn complex64_and_complex32_cells_agree_within_f32_rounding() {
        let f = KernelFixture::centre(1, 1);
        let mut cf = CfSet::one(f.cf_side(), 0.75, -0.125);
        let mut cfc = CfSet::one(f.cf_side(), 0.75, -0.125);
        let vis = unit_vis(1, 1, 4);
        let flags = unflagged(1, 1, 4);
        let weights = unit_weights(1, 1);
        let mapping = build_mapping(1, 1, 1);

        let mut sumwt = vec![0.0; 1];
        let (grid32, _) = run_grid32(&f, &mut cf, &mut cfc, &vis, &flags, &weights,
                                     &mut sumwt, false, &mapping, &[]);

        // and again as a complex128 grid, which accumulates without rounding
        let cf_refs = cf.refs();
        let cfc_refs = cfc.refs();
        let mut grid64 = vec![Complex64::default(); f.grid_len()];
        let mut sumwt = vec![0.0; 1];
        let mut args = f.grid_args(&cf_refs, &cfc_refs, &cf.sides, &cfc.sides,
                                   &mut grid64, &vis, &flags, &weights, &mut sumwt,
                                   false, &mapping, &[]);
        gridder(&mut args, None).expect("gridder");

        let a = grid32[f.centre_cell()];
        let b = grid64[f.centre_cell()];
        assert!((a.re - b.re as f32).abs() < 1e-4 && (a.im - b.im as f32).abs() < 1e-4,
                "f32 cell {:?} must match the f64 cell {:?}", a, b);
    }

    /// `Cell::accumulate` for a complex32 grid: the product arrives as f64, the
    /// addition happens in f64, and the cell rounds **once on store**.  A change
    /// to f32 accumulation (or a `+=` that skips the store) would shift a value
    /// whose first rounding step differs.
    #[test]
    fn cell_accumulate_rounds_once_on_store_in_f64() {
        let mut cell = Complex32::new(1.0, -2.0);
        let prod = Complex64::new(0.25, 0.125);
        cell.accumulate(prod);
        let want_re = (1.0f64 + 0.25) as f32;
        let want_im = (-2.0f64 + 0.125) as f32;
        assert_eq!(cell.re, want_re, "re must be the f64 sum, rounded once");
        assert_eq!(cell.im, want_im);
    }

    // ---- #171: the decorrelation factor is evaluated at the BDA block's mean
    // frequency (as the degridder does), not at the chunk's mean frequency ----

    const SMEAR_C: f64 = 299_792_458.0;

    /// One row at the phase centre of the grid (uvw = u_m, 0, 0), four channels
    /// from 1.0 to 1.9 GHz, two blocks of two channels each (a low and a high
    /// "band"), all channels on grid channel 0.
    fn smear_fixture(u_m: f64) -> KernelFixture {
        let mut f = KernelFixture::centre(1, 4);
        f.uvw = vec![u_m, 0.0, 0.0];
        f.freqs = vec![1.0e9, 1.1e9, 1.8e9, 1.9e9];
        f
    }

    struct Psf {
        centre: Complex64,
        sumwt: f64,
        /// the Jones normalisation sum_sq (sum of W D^2) of grid channel 0
        sum_sq: f64,
    }

    /// Grid the fixture in PSF mode with unit weights, 64-bit cells, an empty
    /// Jones set (so the normalisation sums are filled in) and `smear` as the
    /// decorrelation; return the centre cell, sumwt and sum of W D^2.
    fn grid_psf_blocks(f: &KernelFixture, smear: Option<crate::corr::LSmearing<&[f64]>>,
                       blocks: &[(usize, usize, Vec<i32>)]) -> Psf {
        let cf = CfSet::one(f.cf_side(), 1.0, 0.0);
        let cfc = CfSet::one(f.cf_side(), 1.0, 0.0);
        let cf_refs = cf.refs();
        let cfc_refs = cfc.refs();
        let vis = unit_vis(f.n_rows, f.n_chan, f.n_corr);
        let flags = unflagged(f.n_rows, f.n_chan, f.n_corr);
        let weights = unit_weights(f.n_rows, f.n_chan);
        let mut sumwt = vec![0.0; 1];
        let mapping = mapping_from_blocks(blocks);
        let mut grid = vec![Complex64::default(); f.grid_len()];
        let a0 = vec![0i32; f.n_rows];
        let a1 = vec![1i32; f.n_rows];
        let mut sum_jones = vec![0.0f64; 2];
        let mut sum_jones_chan = vec![0.0f64; 2 * f.n_chan];
        {
            let mut args = f.grid_args(&cf_refs, &cfc_refs, &cf.sides, &cfc.sides,
                                       &mut grid, &vis, &flags, &weights, &mut sumwt,
                                       true, &mapping, &[]);
            args.l_smearing = smear;
            let jones = JonesParams {
                kms: None,
                beam: None,
                a0: &a0,
                a1: &a1,
                coefs: &[],
                mode_interpolation: 0,
                bda_jones_mode: 1,
                apply_amp: false,
                apply_phase: false,
                do_scale_jones: false,
                calib_error: 0.0,
                re_weight_snr: 0.0,
                alpha_reg: None,
                sum_jones: &mut sum_jones,
                sum_jones_chan: &mut sum_jones_chan,
                wave_length_mean: 0.21,
            };
            let stats = gridder(&mut args, Some(jones)).expect("gridder");
            assert_eq!(stats.blocks_gridded as usize, blocks.len());
        }
        // PSF-mode centre cell: every block lands there (u is far below a cell)
        Psf { centre: grid[f.centre_cell()], sumwt: sumwt[0], sum_sq: sum_jones[1] }
    }

    /// The T and the F factor, longhand (not through `Decorrelation`), for the
    /// fixture's single row.
    #[allow(clippy::too_many_arguments)] // test helper: one argument per smearing parameter
    fn longhand_decorr(u_m: f64, dt_u: f64, dt: f64, dnu: f64, l0: f64, nu: f64,
                       t: bool, fsm: bool) -> f64 {
        let sinc = |x: f64| if x == 0.0 { 1.0 } else { x.sin() / x };
        let mut d = 1.0;
        if fsm {
            d *= sinc(std::f64::consts::PI * dnu / SMEAR_C * (u_m * l0));
        }
        if t {
            d *= sinc(std::f64::consts::PI * nu / SMEAR_C * (dt_u * l0 * dt));
        }
        d
    }

    /// The PSF "measurement" diag(D) and the normalisation weight W D^2 use the
    /// block's own mean frequency, compared with `Decorrelation::get` called
    /// directly and with the longhand sinc.
    #[test]
    fn time_decorrelation_uses_the_blocks_mean_frequency_not_the_chunks() {
        let f = smear_fixture(0.0);
        let (dt_u, dt, l0) = (0.1, 8.0, 0.05);
        let uvw_dt = [dt_u, 0.0, 0.0];
        let smear = || Some((&uvw_dt[..], dt, 0.0, true, false, l0, 0.0));
        let d = Decorrelation::new(smear(), &f.uvw);

        let nu_chunk = (1.0e9 + 1.1e9 + 1.8e9 + 1.9e9) / 4.0;
        let nu_lo = (1.0e9 + 1.1e9) / 2.0;
        let nu_hi = (1.8e9 + 1.9e9) / 2.0;
        let (d_lo, d_hi, d_chunk) = (d.get(nu_lo, 0), d.get(nu_hi, 0), d.get(nu_chunk, 0));
        // the point of the test: the three really differ
        assert!(d_lo > d_chunk && d_chunk > d_hi, "{} {} {}", d_lo, d_chunk, d_hi);
        assert!(d_lo - d_hi > 0.03, "pick a case with a visible frequency dependence");
        // and the longhand agrees with Decorrelation::get
        let lh = |nu| longhand_decorr(0.0, dt_u, dt, 0.0, l0, nu, true, false);
        assert!((lh(nu_lo) - d_lo).abs() < 1e-14 && (lh(nu_hi) - d_hi).abs() < 1e-14);

        // each block alone, then both together; two unit-weight channels per block
        let lo = grid_psf_blocks(&f, smear(), &[(0, 2, vec![0])]);
        let hi = grid_psf_blocks(&f, smear(), &[(2, 4, vec![0])]);
        let both = grid_psf_blocks(&f, smear(), &[(0, 2, vec![0]), (2, 4, vec![0])]);
        assert!((lo.centre.re - 2.0 * d_lo).abs() < 1e-12, "{} vs {}", lo.centre.re, 2.0 * d_lo);
        assert!((hi.centre.re - 2.0 * d_hi).abs() < 1e-12, "{} vs {}", hi.centre.re, 2.0 * d_hi);
        assert!((lo.sum_sq - 2.0 * d_lo * d_lo).abs() < 1e-12);
        assert!((hi.sum_sq - 2.0 * d_hi * d_hi).abs() < 1e-12);
        assert_eq!(lo.sumwt, 2.0);
        assert!((both.centre.re - 2.0 * (d_lo + d_hi)).abs() < 1e-12);
        assert!((both.sum_sq - 2.0 * (d_lo * d_lo + d_hi * d_hi)).abs() < 1e-12);
        // the old behaviour (D at the chunk mean for every block) is not this
        assert!((both.centre.re - 4.0 * d_chunk).abs() > 1e-3, "chunk-mean value is the old bug");
        assert!((both.sum_sq - 4.0 * d_chunk * d_chunk).abs() > 1e-3);
    }

    /// Without a T term the factor does not depend on frequency, so the block
    /// frequency changes nothing: the old chunk-mean value is reproduced exactly
    /// (F only, none).  Pinned bitwise on the factor and on the gridded values.
    #[test]
    fn f_only_and_no_decorrelation_do_not_depend_on_the_block_frequency() {
        let u_m = 300.0;
        let f = smear_fixture(u_m);
        let uvw_dt = [0.1, 0.0, 0.0];
        let (dt, dnu, l0) = (8.0, 1.0e7, 0.05);
        let nu_chunk = f.freqs.iter().sum::<f64>() / 4.0;
        let nu_lo = (f.freqs[0] + f.freqs[1]) / 2.0;
        let nu_hi = (f.freqs[2] + f.freqs[3]) / 2.0;

        // F only, with a T-capable uvw_dt that must stay unused
        let f_only = || Some((&uvw_dt[..], dt, dnu, false, true, l0, 0.0));
        let d = Decorrelation::new(f_only(), &f.uvw);
        let want = d.get(nu_chunk, 0);
        assert!(want < 0.99, "the F term must be visible in this test: {}", want);
        assert_eq!(d.get(nu_lo, 0).to_bits(), want.to_bits());
        assert_eq!(d.get(nu_hi, 0).to_bits(), want.to_bits());
        let both = grid_psf_blocks(&f, f_only(), &[(0, 2, vec![0]), (2, 4, vec![0])]);
        let one_block = grid_psf_blocks(&f, f_only(), &[(0, 4, vec![0])]);
        // an all-channel block is the old chunk-mean frequency; a sum of four
        // equal terms, so compare to rounding of the accumulation, not bitwise
        let close = |x: f64, y: f64| (x - y).abs() <= 4.0 * f64::EPSILON * y.abs();
        assert!(close(one_block.centre.re, 4.0 * want));
        assert!(close(one_block.sum_sq, 4.0 * want * want));
        assert!(close(both.centre.re, 4.0 * want));
        assert!(close(both.sum_sq, 4.0 * want * want));
        assert!(close(both.centre.re, one_block.centre.re), "two bands or one: same D");
        let lh = longhand_decorr(u_m, 0.1, dt, dnu, l0, nu_chunk, false, true);
        assert!((lh - want).abs() < 1e-14);

        // no decorrelation at all (empty LSmearing) and T/F both off: exactly 1
        for smear in [None, Some((&uvw_dt[..], dt, dnu, false, false, l0, 0.0))] {
            let r = grid_psf_blocks(&f, smear, &[(0, 2, vec![0]), (2, 4, vec![0])]);
            assert_eq!(r.centre.re, 4.0);
            assert_eq!(r.sum_sq, 4.0);
            assert_eq!(r.sumwt, 4.0);
        }
    }

    /// The gridder's and degridder's frequency for a block are one function of
    /// the same channels: bit-identical, including for awkward values.
    #[test]
    fn block_mean_freq_is_the_plain_left_to_right_mean() {
        let freqs = [1.0e9 + 0.1, 1.1e9 + 0.3, 1.3e9 + 0.7, 1.7e9 + 0.9, 1.9e9 + 0.11];
        for (s, e) in [(0, 1), (0, 5), (1, 4), (3, 5), (2, 3)] {
            let mut want = 0.0f64;
            for &v in &freqs[s..e] {
                want += v;
            }
            want /= (e - s) as f64;
            assert_eq!(crate::corr::block_mean_freq(&freqs, s, e).to_bits(), want.to_bits());
        }
    }

    #[test]
    fn complex64_cell_accumulate_is_a_plain_f64_add() {
        let mut cell = Complex64::new(1.0, -2.0);
        cell.accumulate(Complex64::new(0.25, 0.125));
        assert_eq!(cell, Complex64::new(1.25, -1.875));
    }
}
