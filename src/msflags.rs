//! DDFacet#153 item 5: the io lane's post-processing of an uncached chunk, with the GIL released.
//!
//! `ClassMS.UpdateFlags` and `ReadData` ran, over the chunk's `(nrow, nchan, ncorr)` complex64 data and
//! bool flags (about 0.9 G elements at NGC 7541 shapes), each as its own numpy pass: `isnan`, a mask scatter
//! into the flags, `data[flags] = 1e9`, `flags.any(axis=2)` and the promotion of it to every correlation,
//! 64 per-antenna row masks and fancy copies for the antenna flag fractions, then `visdata[flags] = 1e10` and
//! `visdata[isnan(visdata)] = 0`; and `np.array(sorted(set(times)))` for the unique times.
//!
//! * [`update_flags_core`] (`pyUpdateFlags`) does, per `(row, channel)` cell and in the numpy path's order:
//!   an autocorrelation row is flagged (`flags[A0 == A1] = True`), a NaN real or imaginary part flags its
//!   element (`flags[isnan(data)] = True`), every flagged element of the data becomes `1e9 + 0j`
//!   (`data[flags] = 1e9`), and a cell with any flagged correlation is flagged in all of them
//!   (`flags1 = flags.any(axis=2); flags[flags1] = True`).  The data are only touched where the flags were set
//!   *before* the promotion, exactly as the numpy path leaves them.  It returns the per-antenna flagged
//!   fraction of `flags1` as float64: for antenna `a` the rows with `A0 == a or A1 == a` (an autocorrelation row
//!   once), `count / (rows * nchan or 1)`.
//! * [`zero_flag_core`] (`pyZeroFlagData`): flagged elements become `1e10 + 0j`, then any remaining NaN part
//!   makes the element `0 + 0j`.
//! * [`unique_times_core`] (`pyUniqueTimes`): ascending unique values with `sorted(set(times))` semantics.
//!
//! Flags cross as `u8` bytes (the caller views the bool array as uint8): a numpy bool array can hold any byte, and a
//! Rust `bool` with a byte other than 0/1 is undefined behaviour.  "Flagged" is `byte != 0`, as numpy's truthiness.
//!
//! Anything the kernels do not take (dtype, layout, rank, NaN in the times) answers `None`, and the caller keeps
//! the numpy path.  The bit-for-bit comparison with it is the gate (`TestMSFlagsKernel153.py`).


use num_complex::Complex32;
use rayon::prelude::*;


pub fn is_nan_c(c: &Complex32) -> bool {
    c.re.is_nan() || c.im.is_nan()
}

/// One row: returns the number of channels whose `flags1` (any correlation flagged) is set.
pub fn row_pass(flags: &mut [u8], mut data: Option<&mut [Complex32]>, auto: bool, ncorr: usize) -> u32 {
    let mut count = 0u32;
    for (cell, fl) in flags.chunks_exact_mut(ncorr).enumerate() {
        let mut any = false;
        for (k, f) in fl.iter().enumerate() {
            let mut v = *f != 0 || auto;
            if let Some(d) = data.as_deref_mut() {
                let e = &mut d[cell * ncorr + k];
                v = v || is_nan_c(e);
                if v {
                    *e = Complex32::new(1e9f64 as f32, 0.0);
                }
            }
            any |= v;
        }
        // numpy writes True (1) to every element of a flagged cell, whatever byte it held; the others are untouched
        if any {
            fl.iter_mut().for_each(|f| *f = 1);
            count += 1;
        }
    }
    count
}

/// Steps 1-3 of `UpdateFlags` in place, and the per-antenna fractions of step 3's `flags1`.
pub fn update_flags_core(
    flags: &mut [u8],
    data: Option<&mut [Complex32]>,
    a0: &[i32],
    a1: &[i32],
    nch: usize,
    ncorr: usize,
    na: usize,
) -> Result<Vec<f64>, String> {
    let nrow = a0.len();
    if a1.len() != nrow {
        return Err(format!("A0 has {} rows, A1 {}", nrow, a1.len()));
    }
    if ncorr == 0 {
        return Err("no correlations".into());
    }
    let row_len = nch * ncorr;
    if flags.len() != nrow * row_len {
        return Err(format!("flags have {} elements, expected {} x {} x {}", flags.len(), nrow, nch, ncorr));
    }
    if let Some(d) = &data {
        if d.len() != flags.len() {
            return Err(format!("data have {} elements, flags {}", d.len(), flags.len()));
        }
    }
    let counts: Vec<u32> = if row_len == 0 {
        vec![0; nrow]
    } else {
        match data {
            Some(d) => flags
                .par_chunks_mut(row_len)
                .zip(d.par_chunks_mut(row_len))
                .zip(a0.par_iter().zip(a1.par_iter()))
                .map(|((f, d), (&x, &y))| row_pass(f, Some(d), x == y, ncorr))
                .collect(),
            None => flags
                .par_chunks_mut(row_len)
                .zip(a0.par_iter().zip(a1.par_iter()))
                .map(|(f, (&x, &y))| row_pass(f, None, x == y, ncorr))
                .collect(),
        }
    };
    let mut cnt = vec![0u64; na];
    let mut rows = vec![0u64; na];
    for r in 0..nrow {
        let (x, y) = (a0[r], a1[r]);
        for (i, a) in [x, y].into_iter().enumerate() {
            if a >= 0 && (a as usize) < na && !(i == 1 && y == x) {
                cnt[a as usize] += counts[r] as u64;
                rows[a as usize] += 1;
            }
        }
    }
    Ok((0..na)
        .map(|a| {
            let size = rows[a] * nch as u64;
            cnt[a] as f64 / if size == 0 { 1.0 } else { size as f64 }
        })
        .collect())
}

/// `visdata[flags] = 1e10; visdata[isnan(visdata)] = 0`.
pub fn zero_flag_core(data: &mut [Complex32], flags: &[u8]) -> Result<(), String> {
    if data.len() != flags.len() {
        return Err(format!("data have {} elements, flags {}", data.len(), flags.len()));
    }
    data.par_chunks_mut(1 << 16).zip(flags.par_chunks(1 << 16)).for_each(|(d, f)| {
        for (e, &fl) in d.iter_mut().zip(f) {
            if fl != 0 {
                *e = Complex32::new(1e10f64 as f32, 0.0);
            } else if is_nan_c(e) {
                *e = Complex32::new(0.0, 0.0);
            }
        }
    });
    Ok(())
}

/// `np.array(sorted(set(times)))` for times without NaN (`None` otherwise: a set keeps every NaN object and
/// `sorted` leaves them where the comparisons put them, which is not worth reproducing).  The set keeps the first-seen
/// member of each equal group, which only differs for `+0.0` and `-0.0`; that one is restored after the sort.
pub fn unique_times_core(t: &[f64]) -> Option<Vec<f64>> {
    if t.iter().any(|x| x.is_nan()) {
        return None;
    }
    let first_zero = t.iter().copied().find(|&x| x == 0.0);
    let mut v = t.to_vec();
    v.par_sort_unstable_by(|a, b| a.total_cmp(b));
    v.dedup_by(|b, a| *a == *b);
    if let Some(z) = first_zero {
        if let Ok(i) = v.binary_search_by(|x| x.total_cmp(&z)).or_else(|_| v.binary_search_by(|x| x.total_cmp(&-z))) {
            v[i] = z;
        }
    }
    Some(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn c(re: f32, im: f32) -> Complex32 {
        Complex32::new(re, im)
    }

    /// The numpy path, one pass per statement.
    fn reference(flags: &mut [u8], data: Option<&mut [Complex32]>, a0: &[i32], a1: &[i32], nch: usize, nc: usize, na: usize) -> Vec<f64> {
        let nrow = a0.len();
        for r in 0..nrow {
            if a0[r] == a1[r] {
                flags[r * nch * nc..(r + 1) * nch * nc].iter_mut().for_each(|f| *f = 1);
            }
        }
        if let Some(d) = data {
            for i in 0..flags.len() {
                if is_nan_c(&d[i]) {
                    flags[i] = 1;
                }
            }
            for i in 0..flags.len() {
                if flags[i] != 0 {
                    d[i] = c(1e9, 0.0);
                }
            }
        }
        let f1: Vec<bool> = (0..nrow * nch).map(|i| flags[i * nc..(i + 1) * nc].iter().any(|&f| f != 0)).collect();
        for i in 0..nrow * nch {
            if f1[i] {
                flags[i * nc..(i + 1) * nc].iter_mut().for_each(|f| *f = 1);
            }
        }
        (0..na as i32)
            .map(|a| {
                let rows: Vec<usize> = (0..nrow).filter(|&r| a0[r] == a || a1[r] == a).collect();
                let n: usize = rows.iter().map(|&r| f1[r * nch..(r + 1) * nch].iter().filter(|&&x| x).count()).sum();
                let size = rows.len() * nch;
                n as f64 / if size == 0 { 1.0 } else { size as f64 }
            })
            .collect()
    }

    #[test]
    fn matches_the_statement_by_statement_reference() {
        let (nch, nc, na) = (7usize, 4usize, 5usize);
        let mut a0 = vec![];
        let mut a1 = vec![];
        for _ in 0..3 {
            for i in 0..4 {
                for j in i..4 {
                    a0.push(i);
                    a1.push(j);
                }
            }
        }
        let nrow = a0.len(); // antenna 4 has no rows
        let mut s = 7u64;
        let mut rnd = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 33) as u32
        };
        let n = nrow * nch * nc;
        let flags: Vec<u8> = (0..n).map(|_| match rnd() % 9 { 0 => 1, 1 => 2, 2 => 255, _ => 0 }).collect();
        let data: Vec<Complex32> = (0..n)
            .map(|_| match rnd() % 12 {
                0 => c(f32::NAN, 1.0),
                1 => c(2.0, f32::NAN),
                2 => c(f32::NAN, f32::NAN),
                3 => c(f32::INFINITY, -0.0),
                _ => c(rnd() as f32, -(rnd() as f32)),
            })
            .collect();
        for with_data in [true, false] {
            let (mut f1, mut f2) = (flags.clone(), flags.clone());
            let (mut d1, mut d2) = (data.clone(), data.clone());
            let want = reference(&mut f1, with_data.then_some(&mut d1[..]), &a0, &a1, nch, nc, na);
            let got = update_flags_core(&mut f2, with_data.then_some(&mut d2[..]), &a0, &a1, nch, nc, na).unwrap();
            assert_eq!(f1, f2);
            let bits = |d: &[Complex32]| d.iter().map(|x| (x.re.to_bits(), x.im.to_bits())).collect::<Vec<_>>();
            assert_eq!(bits(&d1), bits(&d2));
            assert_eq!(want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), got.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            assert_eq!(got[4], 0.0); // an antenna with no rows
        }
    }

    #[test]
    fn argument_checks() {
        let mut f = vec![0u8; 2 * 3 * 4];
        let a = [0, 1];
        assert!(update_flags_core(&mut f, None, &a, &[0], 3, 4, 2).is_err());
        assert!(update_flags_core(&mut f, None, &a, &a, 3, 0, 2).is_err());
        assert!(update_flags_core(&mut f, None, &a, &a, 4, 4, 2).is_err());
        let mut d = vec![Complex32::new(0.0, 0.0); 5];
        assert!(update_flags_core(&mut f, Some(&mut d), &a, &a, 3, 4, 2).is_err());
        assert!(zero_flag_core(&mut d, &f).is_err());
        assert!(update_flags_core(&mut f, None, &a, &a, 3, 4, 2).is_ok());
    }

    #[test]
    fn zero_flag_pass() {
        let mut d = vec![c(f32::NAN, 1.0), c(1.0, f32::NAN), c(f32::NAN, 0.0), c(f32::INFINITY, 2.0), c(3.0, 4.0)];
        let f = vec![0u8, 0, 1, 0, 2];
        zero_flag_core(&mut d, &f).unwrap();
        let bits: Vec<_> = d.iter().map(|x| (x.re.to_bits(), x.im.to_bits())).collect();
        let z = (0f32.to_bits(), 0f32.to_bits());
        let t = (1e10f32.to_bits(), 0f32.to_bits());
        assert_eq!(bits, vec![z, z, t, (f32::INFINITY.to_bits(), 2f32.to_bits()), t]);
    }

    #[test]
    fn unique_times_follow_set_semantics() {
        assert_eq!(unique_times_core(&[3.0, 1.0, 3.0, 2.0, 1.0]).unwrap(), vec![1.0, 2.0, 3.0]);
        assert_eq!(unique_times_core(&[]).unwrap(), Vec::<f64>::new());
        let z = |v: Vec<f64>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(z(unique_times_core(&[0.0, -0.0, 1.0]).unwrap()), z(vec![0.0, 1.0]));
        assert_eq!(z(unique_times_core(&[1.0, -0.0, 0.0, -0.0]).unwrap()), z(vec![-0.0, 1.0]));
        assert_eq!(z(unique_times_core(&[-0.0, -1.0]).unwrap()), z(vec![-1.0, -0.0]));
        assert!(unique_times_core(&[1.0, f64::NAN]).is_none());
        assert_eq!(unique_times_core(&[f64::INFINITY, f64::NEG_INFINITY, 0.0]).unwrap(), vec![f64::NEG_INFINITY, 0.0, f64::INFINITY]);
    }
}
