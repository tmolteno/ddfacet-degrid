//! DDFacet#56 Phase 1b: the chunk read in Rust, on the casacure crate.
//!
//! `ClassMS.ReadData` used to read each column of a chunk through the casacure
//! Python binding in view (TaQL + `sort("TIME")`) order, then build the
//! baseline-time order with `sorted(zip(A0, A1, TIME, range(n)))` -- a Python
//! tuple sort over every row -- and apply it to DATA and FLAG by a numpy gather
//! into a second, chunk-sized buffer.  Here:
//!
//! * [`sort_index`] builds the same order (the same tuple key, with the row
//!   number as the last tie-breaker, so the permutation is identical);
//! * `read_rows` fills the caller's buffer with the given **source-table rows
//!   in the given order**, applying the channel/correlation slice per cell, so
//!   the sort is the row list itself and the unsorted copy never exists.
//!
//! Both run with the GIL released.  Anything this path does not handle -- a
//! column the raw path cannot read, a buffer of the wrong dtype or layout --
//! answers `False` and the caller keeps the binding's path: equality with it,
//! byte for byte, is the gate (`TestMSReaderRust.py`).

use casacure::{Table, TableReadError};
use num_complex::Complex32;


/// A stored element, decoded from the data file's byte order.
pub trait Elem: Copy + Send {
    const SIZE: usize;
    fn decode(b: &[u8], le: bool) -> Self;
    fn sub_assign(&mut self, o: Self);
}

macro_rules! scalar_elem {
    ($t:ty, $n:expr) => {
        impl Elem for $t {
            const SIZE: usize = $n;
            fn decode(b: &[u8], le: bool) -> Self {
                let a: [u8; $n] = b[..$n].try_into().unwrap();
                if le { <$t>::from_le_bytes(a) } else { <$t>::from_be_bytes(a) }
            }
            fn sub_assign(&mut self, o: Self) {
                *self -= o;
            }
        }
    };
}
scalar_elem!(i32, 4);
scalar_elem!(f32, 4);
scalar_elem!(f64, 8);

impl Elem for Complex32 {
    const SIZE: usize = 8;
    fn decode(b: &[u8], le: bool) -> Self {
        Complex32::new(f32::decode(&b[0..4], le), f32::decode(&b[4..8], le))
    }
    fn sub_assign(&mut self, o: Self) {
        *self -= o;
    }
}

/// Which elements of a stored cell land in the output, in output order: the
/// pyrap-style inclusive `blc..=trc` step `inc` slice, per numpy axis.
pub fn cell_selection(
    dims: &[usize],
    blc: &[i64],
    trc: &[i64],
    inc: &[i64],
) -> Result<Vec<usize>, String> {
    if blc.is_empty() {
        return Ok((0..dims.iter().product()).collect());
    }
    if blc.len() != dims.len() || trc.len() != dims.len() || inc.len() != dims.len() {
        return Err(format!("slice rank {} vs cell rank {}", blc.len(), dims.len()));
    }
    let mut axes: Vec<Vec<usize>> = Vec::with_capacity(dims.len());
    for k in 0..dims.len() {
        let (b, t, s) = (blc[k], trc[k], inc[k].max(1));
        if b < 0 || t < b || t as usize >= dims[k] {
            return Err(format!("slice [{b}, {t}] outside axis {k} of length {}", dims[k]));
        }
        axes.push((b..=t).step_by(s as usize).map(|i| i as usize).collect());
    }
    // C order over the selected indices
    let mut out = vec![0usize];
    for (k, ax) in axes.iter().enumerate() {
        let stride: usize = dims[k + 1..].iter().product();
        out = out
            .iter()
            .flat_map(|&base| ax.iter().map(move |&i| base + i * stride))
            .collect();
    }
    Ok(out)
}

/// Fill `dst` (`nrow` x `sel.len()` elements) from `col`, rows `start..start+nrow`
/// of `view` (a real table, or a reference table over the requested rows); `subtract` makes it `dst -= column` instead of `dst = column`.
#[allow(clippy::too_many_arguments)]
pub fn fill<T: Elem>(
    view: &Table,
    col: usize,
    start: u64,
    nrow: u64,
    count: usize,
    sel: &[usize],
    subtract: bool,
    dst: &mut [T],
) -> Result<(), TableReadError> {
    let le = !view.dat.header.big_endian;
    let native = le == cfg!(target_endian = "little");
    let n = sel.len();
    let whole = n == count && sel.iter().enumerate().all(|(i, &e)| i == e);
    let name = view.dat.desc.columns[col].name.clone();
    view.getcol_raw(col, start, nrow, |off, _, bytes| {
        if bytes.len() < count * T::SIZE {
            return Err(TableReadError::UnsupportedRaw {
                name: name.clone(),
                reason: format!("stored cell has {} bytes, expected {}", bytes.len(), count * T::SIZE),
            });
        }
        let out = &mut dst[off * n..(off + 1) * n];
        if whole && native && !subtract {
            // the stored cell is the numpy element layout: one memcpy per row
            // SAFETY: `out` is `n` plain numeric elements (no padding, every bit
            // pattern valid), viewed as their `n * SIZE` bytes; `bytes` borrows the
            // mapped file, so the ranges cannot overlap.
            let raw = unsafe {
                std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * T::SIZE)
            };
            raw.copy_from_slice(&bytes[..n * T::SIZE]);
            return Ok(());
        }
        for (o, &e) in out.iter_mut().zip(sel) {
            let v = T::decode(&bytes[e * T::SIZE..], le);
            if subtract { o.sub_assign(v) } else { *o = v }
        }
        Ok(())
    })
}

pub fn fill_bits(
    view: &Table,
    col: usize,
    start: u64,
    nrow: u64,
    count: usize,
    sel: &[usize],
    dst: &mut [bool],
) -> Result<(), TableReadError> {
    let n = sel.len();
    let whole = n == count && sel.iter().enumerate().all(|(i, &e)| i == e);
    let name = view.dat.desc.columns[col].name.clone();
    let mut cell = vec![false; count];
    view.getcol_raw_bits(col, start, nrow, |off, bytes, skip, nelem| {
        if nelem != count || (skip + nelem).div_ceil(8) > bytes.len() {
            return Err(TableReadError::UnsupportedRaw {
                name: name.clone(),
                reason: format!("bit cell of {nelem} elements, expected {count}"),
            });
        }
        if whole {
            casacure::tsm::decode_bits_into(bytes, skip, &mut dst[off * n..(off + 1) * n]);
            return Ok(());
        }
        casacure::tsm::decode_bits_into(bytes, skip, &mut cell);
        for (o, &e) in dst[off * n..(off + 1) * n].iter_mut().zip(sel) {
            *o = cell[e];
        }
        Ok(())
    })
}

/// The baseline-time order of a chunk: indices sorted by `(a0, a1, time, i)`,
/// exactly Python's `sorted(zip(A0, A1, TIME, range(n)))`.
pub fn sort_index(a0: &[i32], a1: &[i32], t: &[f64]) -> Vec<i64> {
    let mut idx: Vec<i64> = (0..a0.len() as i64).collect();
    idx.sort_unstable_by(|&i, &j| {
        let (i, j) = (i as usize, j as usize);
        a0[i]
            .cmp(&a0[j])
            .then(a1[i].cmp(&a1[j]))
            .then(t[i].partial_cmp(&t[j]).unwrap_or(std::cmp::Ordering::Equal))
            .then(i.cmp(&j))
    });
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    pub fn selection_matches_numpy_slicing() {
        // a (5 chan, 4 corr) cell, chans 1..=3 step 2, corrs 0..=3
        let s = cell_selection(&[5, 4], &[1, 0], &[3, 3], &[2, 1]).unwrap();
        assert_eq!(s, vec![4, 5, 6, 7, 12, 13, 14, 15]);
        assert_eq!(cell_selection(&[3], &[], &[], &[]).unwrap(), vec![0, 1, 2]);
        assert!(cell_selection(&[5, 4], &[0, 0], &[5, 3], &[1, 1]).is_err());
    }

    #[test]
    fn sort_is_the_python_tuple_sort() {
        let a0 = [1, 0, 0, 1, 0];
        let a1 = [2, 1, 1, 2, 1];
        let t = [5.0, 7.0, 3.0, 5.0, 3.0];
        // (0,1,3,2) (0,1,3,4) (0,1,7,1) (1,2,5,0) (1,2,5,3)
        assert_eq!(sort_index(&a0, &a1, &t), vec![2, 4, 1, 0, 3]);
    }
}
