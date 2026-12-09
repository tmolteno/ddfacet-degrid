//! The smooth-beam stack's row sums (DDFacet#153 item 1), for the beam collapsed over
//! stations (#131), where the beam power does not depend on the row.
//!
//! For one dump (a set of rows of the imaging weights `W`) and `nd` directions the
//! Python path formed `WW * (JJ**2)[:, :, chanmap]`, an `(nd, nrow, nch)` float32
//! temporary of ~27 MB, and summed it over rows with `np.sum(axis=1)`.  This does the
//! same sums with no temporary:
//!
//! ```text
//! S[d, ch] = sum over rows of  W[row, ch] * JJ2[d, chanmap[ch]]
//! SW[ch]   = sum over rows of  W[row, ch]
//! ```
//!
//! Bit-identical to numpy, which the callers rely on: everything is float32; the
//! product is rounded once (`W * JJ2`, with `JJ2 = JJ**2` already rounded by the
//! caller) and is not fused with the add (Rust never contracts `a * b + c`); and the
//! rows are added **in order**, which is how numpy reduces axis 1 of a C-contiguous
//! `(nd, nrow, nch)` array (and of the strided view of `W`) when `nch >= 2`: the
//! reduced axis is not the innermost, so each column is a plain running sum, not the
//! pairwise sum of an inner-axis reduction.  The sum starts from the first row's value,
//! as numpy's does (so a `-0.0` stays `-0.0`).  With `nch == 1` the reduction is
//! pairwise; the caller must not use this then (`beam_stack_core` refuses it).
//!
//! Single threaded, GIL released: the caller is already one of NCPU Python threads.




/// The kernel on flat row-major slices.  `w` is `(nrows_total, nchan)`, `rows` are the
/// rows of `w` to sum in the order given, `j2` is `(nd, nchan)`, the beam power already
/// expanded onto the channels; `s` is `(nd, nchan)` and `sw` is `(nchan,)`, overwritten.
pub fn beam_stack_core(
    w: &[f32],
    nchan: usize,
    rows: &[usize],
    j2: &[f32],
    nd: usize,
    s: &mut [f32],
    sw: &mut [f32],
) -> Result<(), String> {
    if nchan < 2 {
        return Err(format!(
            "beam_stack: nchan must be >= 2 (numpy sums a single column pairwise), got {}",
            nchan
        ));
    }
    if !w.len().is_multiple_of(nchan) {
        return Err(format!("beam_stack: W has {} elements, not a multiple of nchan {}", w.len(), nchan));
    }
    let nrows_total = w.len() / nchan;
    if j2.len() != nd * nchan {
        return Err(format!("beam_stack: J2 has {} elements, expected nd*nchan = {}", j2.len(), nd * nchan));
    }
    if s.len() != nd * nchan {
        return Err(format!("beam_stack: S has {} elements, expected nd*nchan = {}", s.len(), nd * nchan));
    }
    if sw.len() != nchan {
        return Err(format!("beam_stack: SW has {} elements, expected nchan = {}", sw.len(), nchan));
    }
    if let Some(&r) = rows.iter().find(|&&r| r >= nrows_total) {
        return Err(format!("beam_stack: row {} out of range (W has {} rows)", r, nrows_total));
    }
    let Some((&first, rest)) = rows.split_first() else {
        s.fill(0.0);
        sw.fill(0.0);
        return Ok(());
    };
    let wrow = &w[first * nchan..(first + 1) * nchan];
    sw.copy_from_slice(wrow);
    for d in 0..nd {
        let (sd, jd) = (&mut s[d * nchan..(d + 1) * nchan], &j2[d * nchan..(d + 1) * nchan]);
        for ((o, &wv), &jv) in sd.iter_mut().zip(wrow).zip(jd) {
            *o = wv * jv;
        }
    }
    for &r in rest {
        let wrow = &w[r * nchan..(r + 1) * nchan];
        for (o, &wv) in sw.iter_mut().zip(wrow) {
            *o += wv;
        }
        for d in 0..nd {
            let sd = &mut s[d * nchan..(d + 1) * nchan];
            let jd = &j2[d * nchan..(d + 1) * nchan];
            for ((o, &wv), &jv) in sd.iter_mut().zip(wrow).zip(jd) {
                let p = wv * jv; // rounded here, then added: no fused multiply-add
                *o += p;
            }
        }
    }
    Ok(())
}


/// Everything `beam_stack_blocks_core` reads.  Row-major flat slices throughout.
pub struct BlockStackIn<'a> {
    /// `(nrow, nch)` imaging weights
    pub w: &'a [f32],
    pub nch: usize,
    /// `(nrow, nch, ncorr)` flags, the first correlation as the gridder reads it; empty = none
    pub flags: &'a [bool],
    pub ncorr: usize,
    /// the gridder's BDA mapping (`DATA["BDA.Grid"]`) and its per-block sparsification (or empty)
    pub mapping: &'a [i32],
    pub sparsification: &'a [bool],
    /// the beam time range of each row (negative: not stacked), and each row's antennas
    pub row_tr: &'a [i32],
    pub a0: &'a [i32],
    pub a1: &'a [i32],
    /// the Jones channel and the frequency band of each channel
    pub chanmap: &'a [usize],
    pub chanband: &'a [usize],
    pub nb: usize,
    /// `|J_xx|`, `|J_yy|`, `(ntr, nd, na, njch)`
    pub jxx: &'a [f32],
    pub jyy: &'a [f32],
    pub ntr: usize,
    pub nd: usize,
    pub na: usize,
    pub njch: usize,
    /// the facet of each direction (index into `facet_lm`), and each facet's decorrelation
    /// location `(l, m)`
    pub dir_facet: &'a [usize],
    pub facet_lm: &'a [f64],
    /// the gridder's decorrelation inputs; `uvw_dt` `None` = no decorrelation (D = 1)
    pub uvw: &'a [f64],
    pub uvw_dt: Option<&'a [f64]>,
    pub dt: f64,
    pub dnu: f64,
    pub tsmear: bool,
    pub fsmear: bool,
    pub freqs: &'a [f64],
}

/// The smooth-beam stack with the gridder's own weights (DDFacet#172).  The gridder's
/// Jones norm is `sum(W D^2 BB) / sum(W D^2)`, with `D` the decorrelation factor of the BDA
/// block (`Decorrelation::get` at the block's middle row, at the block's mean frequency
/// and at the facet's decorrelation location).  This forms the same sums for the
/// directions of a stack, `D` taken at the facet each direction belongs to:
///
/// ```text
/// S[b, d]  = sum over blocks, vis (r, c) in band b of  W[r,c] * D2[block, facet(d)] * BB[tr(r), d, a0(r), a1(r), jch(c)]
/// SW[b, f] = sum over the same vis of                  W[r,c] * D2[block, f]
/// ```
///
/// `BB = JJ^2`, `JJ = (|Jxx_a0| |Jxx_a1| + |Jyy_a0| |Jyy_a1|) / 2`, as the numpy path forms
/// it.  The block rules are the gridder's: a block outside the channel range or masked
/// out by the sparsification is skipped, so is a row outside the chunk and a flagged
/// visibility.  Within a block the weights are summed per `(time range, Jones channel,
/// band, antenna pair)` first, so a block costs one pass over the directions per
/// distinct key (one, for a block of one baseline inside one beam interval) and not one per
/// visibility.  Accumulation is in f64.  `s` is `(nb, nd)`, `sw` is `(nb, nf)`, overwritten.
pub fn beam_stack_blocks_core(a: &BlockStackIn, s: &mut [f64], sw: &mut [f64]) -> Result<(), String> {
    use crate::blockmap::BlockMap;
    use crate::corr::{block_mean_freq, Decorrelation};

    let (nch, nd, na, njch, ntr, nb) = (a.nch, a.nd, a.na, a.njch, a.ntr, a.nb);
    if nch == 0 || na == 0 || njch == 0 {
        return Err("beam_stack_blocks: empty channel, antenna or Jones-channel axis".to_string());
    }
    if !a.w.len().is_multiple_of(nch) {
        return Err(format!("beam_stack_blocks: W has {} elements, not a multiple of nch {}", a.w.len(), nch));
    }
    let n_rows = a.w.len() / nch;
    for (name, len) in [("row_tr", a.row_tr.len()), ("a0", a.a0.len()), ("a1", a.a1.len())] {
        if len != n_rows {
            return Err(format!("beam_stack_blocks: {} has {} entries, W has {} rows", name, len, n_rows));
        }
    }
    if a.uvw.len() != 3 * n_rows {
        return Err(format!("beam_stack_blocks: uvw has {} elements, expected {}", a.uvw.len(), 3 * n_rows));
    }
    if let Some(d) = a.uvw_dt {
        if d.len() != 3 * n_rows {
            return Err(format!("beam_stack_blocks: uvw_dt has {} elements, expected {}", d.len(), 3 * n_rows));
        }
    }
    if a.freqs.len() < nch || a.chanmap.len() != nch || a.chanband.len() != nch {
        return Err("beam_stack_blocks: freqs, chanmap and chanband must cover the channels".to_string());
    }
    if a.chanmap.iter().any(|&c| c >= njch) {
        return Err("beam_stack_blocks: a chanmap entry is outside the Jones channels".to_string());
    }
    if a.chanband.iter().any(|&b| b >= nb) {
        return Err("beam_stack_blocks: a chanband entry is outside the bands".to_string());
    }
    if !a.flags.is_empty() && (a.ncorr == 0 || a.flags.len() != n_rows * nch * a.ncorr) {
        return Err(format!("beam_stack_blocks: flags has {} elements, expected nrow*nch*ncorr", a.flags.len()));
    }
    let jlen = ntr * nd * na * njch;
    if a.jxx.len() != jlen || a.jyy.len() != jlen {
        return Err(format!("beam_stack_blocks: Jxx/Jyy have {}/{} elements, expected {}", a.jxx.len(), a.jyy.len(), jlen));
    }
    if a.dir_facet.len() != nd || !a.facet_lm.len().is_multiple_of(2) {
        return Err("beam_stack_blocks: dir_facet must have one entry per direction, facet_lm 2 per facet".to_string());
    }
    let nf = a.facet_lm.len() / 2;
    if a.dir_facet.iter().any(|&f| f >= nf) {
        return Err("beam_stack_blocks: a dir_facet entry is outside the facets".to_string());
    }
    if s.len() != nb * nd || sw.len() != nb * nf {
        return Err(format!("beam_stack_blocks: S/SW have {}/{} elements, expected {}/{}", s.len(), sw.len(), nb * nd, nb * nf));
    }
    if na > 1 && a.a0.iter().chain(a.a1.iter()).any(|&x| x < 0 || x as usize >= na) {
        return Err("beam_stack_blocks: an antenna index is outside the beam's antenna axis".to_string());
    }
    if a.row_tr.iter().any(|&t| t >= 0 && t as usize >= ntr) {
        return Err("beam_stack_blocks: a row_tr entry is outside the beam time ranges".to_string());
    }
    s.fill(0.0);
    sw.fill(0.0);

    let map = BlockMap::parse(a.mapping)?;
    if !a.sparsification.is_empty() && a.sparsification.len() != map.n_blocks() {
        return Err("beam_stack_blocks: sparsification must have one entry per block".to_string());
    }
    let decs: Vec<Decorrelation> = (0..nf)
        .map(|f| {
            let ls = a.uvw_dt.map(|d| (d, a.dt, a.dnu, a.tsmear, a.fsmear, a.facet_lm[2 * f], a.facet_lm[2 * f + 1]));
            Decorrelation::new(ls, a.uvw)
        })
        .collect();
    // facets that some direction belongs to; the others need no D
    let mut used = vec![false; nf];
    for &f in a.dir_facet {
        used[f] = true;
    }
    let mut d2 = vec![1.0f64; nf];
    // (tr, jch, band, a0, a1) -> sum of W, per block
    let mut entries: Vec<([usize; 5], f64)> = Vec::new();

    for (i_block, block) in map.blocks().enumerate() {
        let block = block?;
        let (ch_start, ch_end) = (block.ch_start, block.ch_end);
        if ch_start >= nch || ch_end > nch || ch_start >= ch_end {
            continue;
        }
        if !a.sparsification.is_empty() && !a.sparsification[i_block] {
            continue;
        }
        entries.clear();
        for &row in block.rows {
            if row < 0 || row as usize >= n_rows {
                continue;
            }
            let r = row as usize;
            if a.row_tr[r] < 0 {
                continue;
            }
            let tr = a.row_tr[r] as usize;
            let (ia0, ia1) = if na == 1 { (0, 0) } else { (a.a0[r] as usize, a.a1[r] as usize) };
            for c in ch_start..ch_end {
                if !a.flags.is_empty() && a.flags[(r * nch + c) * a.ncorr] {
                    continue;
                }
                let key = [tr, a.chanmap[c], a.chanband[c], ia0, ia1];
                let wv = a.w[r * nch + c] as f64;
                match entries.iter_mut().find(|e| e.0 == key) {
                    Some(e) => e.1 += wv,
                    None => entries.push((key, wv)),
                }
            }
        }
        if entries.is_empty() {
            continue;
        }
        // the gridder's D: the block's middle row, the block's mean frequency
        let mid = block.rows[block.rows.len() / 2];
        let freq = block_mean_freq(a.freqs, ch_start, ch_end);
        for f in 0..nf {
            if used[f] {
                d2[f] = if mid >= 0 && (mid as usize) < n_rows {
                    let d = decs[f].get(freq, mid as usize);
                    d * d
                } else {
                    1.0
                };
            }
        }
        for &([tr, jch, band, ia0, ia1], wsum) in &entries {
            for f in 0..nf {
                if used[f] {
                    sw[band * nf + f] += wsum * d2[f];
                }
            }
            let srow = &mut s[band * nd..(band + 1) * nd];
            for (d, o) in srow.iter_mut().enumerate() {
                let base = (tr * nd + d) * na;
                let (x0, x1) = ((base + ia0) * njch + jch, (base + ia1) * njch + jch);
                let jj = (a.jxx[x0] * a.jxx[x1] + a.jyy[x0] * a.jyy[x1]) / 2.0;
                let bb = (jj * jj) as f64;
                *o += wsum * d2[a.dir_facet[d]] * bb;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32) / (1u64 << 24) as f32
    }

    fn reference(w: &[f32], nchan: usize, rows: &[usize], j2: &[f32], nd: usize) -> (Vec<f32>, Vec<f32>) {
        let mut s = vec![0f32; nd * nchan];
        let mut sw = vec![0f32; nchan];
        for (k, &r) in rows.iter().enumerate() {
            for ch in 0..nchan {
                let wv = w[r * nchan + ch];
                sw[ch] = if k == 0 { wv } else { sw[ch] + wv };
                for d in 0..nd {
                    let p = wv * j2[d * nchan + ch];
                    let o = &mut s[d * nchan + ch];
                    *o = if k == 0 { p } else { *o + p };
                }
            }
        }
        (s, sw)
    }

    fn data(nrows: usize, nchan: usize, nd: usize) -> (Vec<f32>, Vec<f32>) {
        let mut seed = 7u64;
        let w: Vec<f32> = (0..nrows * nchan).map(|_| lcg(&mut seed) * 3.0).collect();
        let j2: Vec<f32> = (0..nd * nchan).map(|_| lcg(&mut seed) * 10.0).collect();
        (w, j2)
    }

    #[test]
    fn matches_a_sequential_reference_bit_for_bit() {
        for &(nrows, nchan, nd, nsel) in &[(37, 5, 1, 37), (101, 130, 4, 99), (9, 2, 3, 1), (64, 17, 33, 50)] {
            let (w, j2) = data(nrows, nchan, nd);
            let rows: Vec<usize> = (0..nsel).map(|i| (i * 7 + 3) % nrows).collect();
            let (rs, rsw) = reference(&w, nchan, &rows, &j2, nd);
            let mut s = vec![9f32; nd * nchan];
            let mut sw = vec![9f32; nchan];
            beam_stack_core(&w, nchan, &rows, &j2, nd, &mut s, &mut sw).unwrap();
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&s), bits(&rs));
            assert_eq!(bits(&sw), bits(&rsw));
        }
    }

    #[test]
    fn no_rows_gives_zeros_and_overwrites() {
        let (w, j2) = data(4, 3, 2);
        let mut s = vec![5f32; 6];
        let mut sw = vec![5f32; 3];
        beam_stack_core(&w, 3, &[], &j2, 2, &mut s, &mut sw).unwrap();
        assert!(s.iter().chain(sw.iter()).all(|&x| x == 0.0));
    }

    #[test]
    fn the_first_row_is_the_start_so_negative_zero_survives() {
        let w = vec![-0.0f32, -0.0, 0.0, 0.0];
        let j2 = vec![1.0f32, 1.0];
        let mut s = vec![0f32; 2];
        let mut sw = vec![0f32; 2];
        beam_stack_core(&w, 2, &[0], &j2, 1, &mut s, &mut sw).unwrap();
        assert!(s[0].is_sign_negative() && sw[0].is_sign_negative());
    }

    #[test]
    fn argument_checks() {
        let (w, j2) = data(4, 3, 2);
        let mut s = vec![0f32; 6];
        let mut sw = vec![0f32; 3];
        let e = |r: Result<(), String>| r.unwrap_err();
        assert!(e(beam_stack_core(&w, 1, &[0], &j2, 2, &mut s, &mut sw)).contains("nchan must be >= 2"));
        assert!(e(beam_stack_core(&w, 0, &[0], &j2, 2, &mut s, &mut sw)).contains("nchan must be >= 2"));
        assert!(e(beam_stack_core(&w[..11], 3, &[0], &j2, 2, &mut s, &mut sw)).contains("multiple of nchan"));
        assert!(e(beam_stack_core(&w, 3, &[4], &j2, 2, &mut s, &mut sw)).contains("out of range"));
        assert!(e(beam_stack_core(&w, 3, &[0], &j2[..5], 2, &mut s, &mut sw)).contains("J2 has"));
        assert!(e(beam_stack_core(&w, 3, &[0], &j2, 2, &mut s[..5], &mut sw)).contains("S has"));
        assert!(e(beam_stack_core(&w, 3, &[0], &j2, 2, &mut s, &mut sw[..2])).contains("SW has"));
        assert!(beam_stack_core(&w, 3, &[3, 0, 3], &j2, 2, &mut s, &mut sw).is_ok());
    }

    // ---- the block stack (#172) ----

    use crate::corr::{block_mean_freq, Decorrelation};

    /// A BDA mapping buffer from `(ch_start, ch_end, rows)` blocks.
    fn mapping(blocks: &[(i32, i32, Vec<i32>)]) -> Vec<i32> {
        let mut m = vec![blocks.len() as i32, 0];
        for b in blocks {
            m.push(b.2.len() as i32 + 2);
        }
        for b in blocks {
            m.push(b.0);
            m.push(b.1);
            m.extend_from_slice(&b.2);
        }
        m
    }

    struct Case {
        w: Vec<f32>,
        flags: Vec<bool>,
        map: Vec<i32>,
        row_tr: Vec<i32>,
        a0: Vec<i32>,
        a1: Vec<i32>,
        chanmap: Vec<usize>,
        chanband: Vec<usize>,
        jxx: Vec<f32>,
        jyy: Vec<f32>,
        dir_facet: Vec<usize>,
        facet_lm: Vec<f64>,
        uvw: Vec<f64>,
        uvw_dt: Vec<f64>,
        freqs: Vec<f64>,
    }
    const NROW: usize = 14;
    const NCH: usize = 6;
    const NA: usize = 3;
    const NJCH: usize = 2;
    const NTR: usize = 3;
    const ND: usize = 5;
    const NB: usize = 2;
    const NF: usize = 3;

    fn case() -> Case {
        let mut seed = 99u64;
        let w: Vec<f32> = (0..NROW * NCH).map(|_| lcg(&mut seed) * 3.0).collect();
        let mut flags = vec![false; NROW * NCH * 4];
        flags[(4 * NCH + 3) * 4] = true; // one flagged visibility
        flags[(4 * NCH + 4) * 4 + 1] = true; // a flag on another correlation: not read
        let blocks = vec![
            (0, 3, vec![0, 1, 2]),
            (3, 6, vec![3, 4, 5, 6]),
            (0, 2, vec![7, 8]),
            (2, 3, vec![9]),
            (3, 6, vec![10, 11, 12, 13]),
            (0, 9, vec![0]), // channel range outside the data: skipped
        ];
        let jl = NTR * ND * NA * NJCH;
        Case {
            w,
            flags,
            map: mapping(&blocks),
            row_tr: (0..NROW as i32).map(|r| if r == 9 { -1 } else { r % NTR as i32 }).collect(),
            a0: (0..NROW as i32).map(|r| r % NA as i32).collect(),
            a1: (0..NROW as i32).map(|r| (r + 1) % NA as i32).collect(),
            chanmap: vec![0, 0, 0, 1, 1, 1],
            chanband: vec![0, 0, 0, 1, 1, 1],
            jxx: (0..jl).map(|_| 0.2 + lcg(&mut seed)).collect(),
            jyy: (0..jl).map(|_| 0.2 + lcg(&mut seed)).collect(),
            dir_facet: vec![0, 0, 1, 2, 1],
            facet_lm: vec![0.01, -0.02, 0.05, 0.04, -0.07, 0.03],
            uvw: (0..NROW * 3).map(|_| (lcg(&mut seed) as f64 - 0.5) * 4000.0).collect(),
            uvw_dt: (0..NROW * 3).map(|_| (lcg(&mut seed) as f64 - 0.5) * 2.0).collect(),
            freqs: (0..NCH).map(|i| 1.28e9 + 1.0e7 * i as f64).collect(),
        }
    }

    fn input<'a>(c: &'a Case, uvw_dt: Option<&'a [f64]>, tsmear: bool, fsmear: bool) -> BlockStackIn<'a> {
        BlockStackIn {
            w: &c.w,
            nch: NCH,
            flags: &c.flags,
            ncorr: 4,
            mapping: &c.map,
            sparsification: &[],
            row_tr: &c.row_tr,
            a0: &c.a0,
            a1: &c.a1,
            chanmap: &c.chanmap,
            chanband: &c.chanband,
            nb: NB,
            jxx: &c.jxx,
            jyy: &c.jyy,
            ntr: NTR,
            nd: ND,
            na: NA,
            njch: NJCH,
            dir_facet: &c.dir_facet,
            facet_lm: &c.facet_lm,
            uvw: &c.uvw,
            uvw_dt,
            dt: 8.0,
            dnu: 1.0e7,
            tsmear,
            fsmear,
            freqs: &c.freqs,
        }
    }

    /// The sums longhand, one visibility at a time, with `Decorrelation::get` as the gridder
    /// calls it: the block's middle row, `block_mean_freq`, the facet's location.
    fn block_reference(c: &Case, a: &BlockStackIn, skip_block: Option<usize>) -> (Vec<f64>, Vec<f64>) {
        let blocks = [
            (0usize, 3usize, vec![0usize, 1, 2]),
            (3, 6, vec![3, 4, 5, 6]),
            (0, 2, vec![7, 8]),
            (2, 3, vec![9]),
            (3, 6, vec![10, 11, 12, 13]),
        ];
        let decs: Vec<Decorrelation> = (0..NF)
            .map(|f| {
                Decorrelation::new(
                    a.uvw_dt.map(|d| (d, a.dt, a.dnu, a.tsmear, a.fsmear, c.facet_lm[2 * f], c.facet_lm[2 * f + 1])),
                    &c.uvw,
                )
            })
            .collect();
        let mut s = vec![0f64; NB * ND];
        let mut sw = vec![0f64; NB * NF];
        for (ib, (c0, c1, rows)) in blocks.iter().enumerate() {
            if Some(ib) == skip_block {
                continue;
            }
            let freq = block_mean_freq(&c.freqs, *c0, *c1);
            let mid = rows[rows.len() / 2];
            for &r in rows {
                if c.row_tr[r] < 0 {
                    continue;
                }
                for ch in *c0..*c1 {
                    if c.flags[(r * NCH + ch) * 4] {
                        continue;
                    }
                    let wv = c.w[r * NCH + ch] as f64;
                    let band = c.chanband[ch];
                    for f in 0..NF {
                        let d = decs[f].get(freq, mid);
                        sw[band * NF + f] += wv * d * d;
                    }
                    for d in 0..ND {
                        let dv = decs[c.dir_facet[d]].get(freq, mid);
                        let base = (c.row_tr[r] as usize * ND + d) * NA;
                        let x0 = (base + c.a0[r] as usize) * NJCH + c.chanmap[ch];
                        let x1 = (base + c.a1[r] as usize) * NJCH + c.chanmap[ch];
                        let jj = (c.jxx[x0] * c.jxx[x1] + c.jyy[x0] * c.jyy[x1]) / 2.0;
                        s[band * ND + d] += wv * dv * dv * ((jj * jj) as f64);
                    }
                }
            }
        }
        (s, sw)
    }

    fn close(a: &[f64], b: &[f64]) {
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= 1e-12 * y.abs().max(1e-30), "{} vs {}", x, y);
        }
    }

    #[test]
    fn block_stack_weights_are_w_times_the_gridders_decorrelation_squared() {
        let c = case();
        for &(ts, fs) in &[(true, true), (true, false), (false, true)] {
            let a = input(&c, Some(&c.uvw_dt), ts, fs);
            let (mut s, mut sw) = (vec![7f64; NB * ND], vec![7f64; NB * NF]);
            beam_stack_blocks_core(&a, &mut s, &mut sw).unwrap();
            let (rs, rsw) = block_reference(&c, &a, None);
            close(&s, &rs);
            close(&sw, &rsw);
            // D really enters: not the plain W-weighted sums
            let b = input(&c, None, false, false);
            let (mut s1, mut sw1) = (vec![0f64; NB * ND], vec![0f64; NB * NF]);
            beam_stack_blocks_core(&b, &mut s1, &mut sw1).unwrap();
            assert!(sw.iter().zip(&sw1).any(|(x, y)| (x - y).abs() > 1e-6 * y));
        }
    }

    #[test]
    fn block_stack_without_decorrelation_is_bit_identical_to_d_equal_one() {
        let c = case();
        let run = |a: &BlockStackIn| {
            let (mut s, mut sw) = (vec![0f64; NB * ND], vec![0f64; NB * NF]);
            beam_stack_blocks_core(a, &mut s, &mut sw).unwrap();
            (s.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), sw.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
        };
        // no uvw_dt (DecorrMode ""), and uvw_dt with both smear terms off: D is exactly 1
        let none = run(&input(&c, None, false, false));
        assert_eq!(none, run(&input(&c, Some(&c.uvw_dt), false, false)));
        // and it is the plain W-weighted sums, in the block order
        let (rs, rsw) = block_reference(&c, &input(&c, None, false, false), None);
        let (mut s, mut sw) = (vec![0f64; NB * ND], vec![0f64; NB * NF]);
        beam_stack_blocks_core(&input(&c, None, false, false), &mut s, &mut sw).unwrap();
        close(&s, &rs);
        close(&sw, &rsw);
        // every facet's SW is then the same plain sum of W
        for b in 0..NB {
            assert_eq!(sw[b * NF], sw[b * NF + 1]);
            assert_eq!(sw[b * NF], sw[b * NF + 2]);
        }
    }

    #[test]
    fn block_stack_skips_what_the_gridder_skips() {
        let mut c = case();
        let (mut s, mut sw) = (vec![0f64; NB * ND], vec![0f64; NB * NF]);
        // sparsification masks block 2 out
        let spars = vec![true, true, false, true, true, true];
        {
            let mut a = input(&c, Some(&c.uvw_dt), true, true);
            a.sparsification = &spars;
            beam_stack_blocks_core(&a, &mut s, &mut sw).unwrap();
            let (rs, rsw) = block_reference(&c, &a, Some(2));
            close(&s, &rs);
            close(&sw, &rsw);
            let mut bad = input(&c, Some(&c.uvw_dt), true, true);
            bad.sparsification = &spars[..5];
            assert!(beam_stack_blocks_core(&bad, &mut s, &mut sw).unwrap_err().contains("sparsification"));
        }
        // a mid row outside the chunk gives D = 1 for the block and does not panic
        c.map = mapping(&[(0, 3, vec![0, 99])]);
        let a = input(&c, Some(&c.uvw_dt), true, true);
        let (mut s2, mut sw2) = (vec![0f64; NB * ND], vec![0f64; NB * NF]);
        beam_stack_blocks_core(&a, &mut s2, &mut sw2).unwrap();
        let mut plain = (vec![0f64; NB * ND], vec![0f64; NB * NF]);
        beam_stack_blocks_core(&input(&c, None, false, false), &mut plain.0, &mut plain.1).unwrap();
        close(&s2, &plain.0);
        close(&sw2, &plain.1);
    }

    #[test]
    fn block_stack_argument_checks() {
        let c = case();
        let (mut s, mut sw) = (vec![0f64; NB * ND], vec![0f64; NB * NF]);
        let err = |a: &BlockStackIn, s: &mut [f64], sw: &mut [f64]| beam_stack_blocks_core(a, s, sw).unwrap_err();
        let mut a = input(&c, Some(&c.uvw_dt), true, true);
        a.dir_facet = &[0, 0, 1, 2, 3];
        assert!(err(&a, &mut s, &mut sw).contains("dir_facet"));
        let a = input(&c, Some(&c.uvw_dt), true, true);
        assert!(err(&a, &mut s[..3], &mut sw).contains("S/SW"));
        let mut a = input(&c, Some(&c.uvw_dt), true, true);
        a.chanband = &[0, 0, 0, 1, 1, 2];
        assert!(err(&a, &mut s, &mut sw).contains("chanband"));
        let short = &c.uvw_dt[..10];
        let a = input(&c, Some(short), true, true);
        assert!(err(&a, &mut s, &mut sw).contains("uvw_dt"));
    }
}
