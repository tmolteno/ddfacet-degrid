//! Python-level array helpers, ported from the C++ extension `_pyArrays3x`
//! (`DDFacet/Gridder/Arrays.cc`) so the C++ backend can eventually be retired.
//!
//! These are the flat, blocked array operations the deconvolution machines use
//! to find the brightest pixel and to accumulate model facets:
//!
//! * `pyAddArray` / `pyProdArray` / `pyDivArray` -- `A[block] op= B * factor`
//!   over a blocked row range, in place in `A`;
//! * `pyWhereMax` / `pyWhereMaxMask` -- the argmax of a 2-D plane, reduced over
//!   blocks, optionally skipping masked pixels;
//! * `pySetOMPNumThreads` / `pySetDynamicOMPNumThreads` -- kept as no-ops.
//!
//! # Deliberate deviations from the C++ (all documented, none numeric)
//!
//! * **Parallelism is rayon, not OpenMP.**  The blocks are independent, so
//!   `par_iter` replaces `#pragma omp parallel for` directly.  The two
//!   `set*OMP*Threads` entry points therefore have nothing to set: they exist
//!   because `AsyncProcessPool` and `DDF.py` call them to stop OpenMP
//!   oversubscribing a worker that is itself a process.  Rayon sizes its own
//!   pool, so these accept the argument and return `None` -- removing the
//!   oversubscription *reason* rather than the call.
//! * **No out-of-bounds read.**  The C++ loops `j_a` to `a_y1` without clamping
//!   it to the array's second dimension, so edges that exceed the shape read
//!   past the end of the buffer.  Every caller passes in-range edges today; this
//!   port clamps instead, which cannot change a result that was not already
//!   undefined.
//! * **Arrays are named when a conversion fails.**  The C++ returns whatever
//!   `PyArray_ContiguousFromObject` gives, and a wrong dtype shows up as a
//!   downstream attribute error; here the argument name travels with the error,
//!   the same convention `lib.rs::force_array` adopted after #18.
//!
//! Everything numeric is intended to be **bit-identical**: iteration order
//! within a block is the same, the comparisons are the same strict `>`, and the
//! global reduction keeps the same first-block-wins tie-break.
//!
//! # Parity, measured (stage-1 acceptance of #25)
//!
//! 200 random cases per helper, Rust against the C++ extension built in this
//! checkout, comparing float32 output bit for bit:
//!
//! | helper | bit-exact | worst |
//! |---|---|---|
//! | `pyAddArray` | 200/200 | 0 ULP |
//! | `pyProdArray` | 200/200 | 0 ULP |
//! | `pyWhereMax` | 200/200 | 0 ULP |
//! | `pyWhereMaxMask` | 200/200 | 0 ULP |
//! | `pyDivArray` | 23/200 | **2 ULP** |
//!
//! **`pyDivArray` cannot be made bit-exact against this reference, and the
//! reason is the reference.**  The C++ extension is compiled with `-ffast-math`
//! (`Gridder/CMakeLists.txt:6`, `ENABLE_FAST_MATH` default ON), which permits
//! GCC to reassociate floating-point expressions.  Two consequences, both
//! measured rather than argued:
//!
//! * for multiplication the reassociation is recoverable -- the C++ computes
//!   `(a * b) * factor` where the source says `a * (b * factor)`, and `Prod`
//!   below matches that order, which is why it is exact;
//! * for division no order matches (`a / (b*factor)`, `(a / b) / factor`,
//!   `a * (1 / (b*factor))` and `(a / factor) / b` were each tried): the C++
//!   result is 1 ULP from the correctly-rounded quotient and so is this port's,
//!   in different directions.  Matching it would mean reproducing one compiler's
//!   fast-math code generation, which is not a stable target.
//!
//! `pyDivArray` is therefore held to <= 2 ULP, and it is worth noting that
//! neither implementation is the correctly-rounded one.
//!
//! **The exactness of `pyProdArray` is conditional, and the condition is a build
//! detail of the reference.**  It holds because the port reproduces the order
//! GCC emits for this source under `-ffast-math`; it is therefore a property of
//! that build's code generation, not of either implementation's maths.  A change
//! to `ENABLE_FAST_MATH`, to the compiler, to its version or to its optimisation
//! level can move the reference without touching this file, so **the parity run
//! must be repeated whenever the reference build changes** -- and a fresh image
//! is such a change.  The per-helper table above is the record to compare
//! against, and it is kept as counts rather than as a verdict for that reason.

use rayon::prelude::*;


/// Which operation `op_array` applies to the pair of pixels.
#[derive(Copy, Clone)]
pub enum ArrayOp {
    Add,
    Prod,
    Div,
}

impl ArrayOp {
    /// Apply the operation, in the order the reference build uses.
    ///
    /// `b` has already been multiplied by `factor` by the caller, which is what
    /// the C++ passes into its functor (`b[i_b * NYb + j_b] * factor`).
    ///
    /// `Prod` is deliberately written `(a * b) * factor` and **not**
    /// `a * (b * factor)`, which is the same expression before rounding.  The
    /// C++ extension is compiled with `-ffast-math` (`Gridder/CMakeLists.txt:6`,
    /// default ON), and GCC reassociates the product, so the reference produces
    /// `(a * b) * factor`.  Matching the *reassociated* order is what makes the
    /// cross-check exact; see the parity note in the module header.
    /// `b` is the raw source pixel; `factor` is applied here so that each
    /// operation can use the reference build's own association.
    #[inline]
    pub fn apply(self, a: &mut f32, b: f32, factor: f32) {
        match self {
            ArrayOp::Add => *a += b * factor,
            // NOT `a * (b * factor)`: same expression before rounding, but GCC
            // reassociates the C++ under -ffast-math to this order
            ArrayOp::Prod => *a = (*a * b) * factor,
            ArrayOp::Div => *a /= b * factor,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            ArrayOp::Add => "pyAddArray",
            ArrayOp::Prod => "pyProdArray",
            ArrayOp::Div => "pyDivArray",
        }
    }
}

/// The blocked `A op= B * factor` kernel shared by the three operation entries.
///
/// Mirrors `pyOpArray` in `Arrays.cc:191-232`:
///
/// * `aedge = [a_x0, a_x1, a_y0, a_y1]` bounds the *rows* of `A` and the
///   *columns* touched; `bedge = [b_x0, b_y0, ...]` is the origin of the
///   corresponding window in `B`;
/// * `blocks` are `N+1` row boundaries, so block `i` is
///   `blocks[i] .. min(blocks[i+1], a_x1)`;
/// * the offset between the two windows is constant, so `i_b = b_x0 + i_a - a_x0`
///   and `j_b = b_y0 + j_a - a_y0`.
///
/// Takes plain slices and scalars rather than numpy handles so it can be called
/// from the parallel region *and* unit-tested without Python.  The slices are
/// `A` and `B` seen as flat C-order buffers.
#[allow(clippy::too_many_arguments)]
pub fn apply_blocks(
    a_flat: &mut [f32],
    nx_a: i64,
    ny_a: i64,
    b_flat: &[f32],
    nx_b: i64,
    ny_b: i64,
    aedge: [i64; 4],
    bedge: [i64; 4],
    factor: f32,
    blocks: &[i32],
    op: ArrayOp,
) {
    if blocks.len() < 2 {
        return;
    }
    let (a_x0, a_x1, a_y0, a_y1) = (aedge[0], aedge[1], aedge[2], aedge[3]);
    let (b_x0, b_y0) = (bedge[0], bedge[2]);
    let n_blocks = blocks.len() - 1;

    // One row per element of this mask, so `par_chunks_mut` over it hands each
    // block a disjoint `&mut [f32]` of exactly its own rows -- an `Fn` closure
    // with no lock, and no arithmetic that can be wrong when the blocks do not
    // partition the rows evenly.
    let mut live = [false; 0].to_vec();
    live.resize(nx_a.max(0) as usize, false);
    for iblock in 0..n_blocks {
        let start = (blocks[iblock] as i64).max(0).min(nx_a);
        let end = (blocks[iblock + 1] as i64).min(a_x1).min(nx_a).max(start);
        for row in live.iter_mut().take(end as usize).skip(start as usize) {
            *row = true;
        }
    }
    let live: &[bool] = &live;
    let ny = ny_a.max(0) as usize;
    let flat: &mut [f32] = a_flat;
    let b_flat: &[f32] = b_flat;

    flat.par_chunks_mut(ny.max(1))
        .enumerate()
        .for_each(|(i_a, body)| {
            if !live.get(i_a).copied().unwrap_or(false) {
                return;
            }
            let i_a = i_a as i64;
            let j_end = a_y1.min(ny_a);
            let i_b = b_x0 + i_a - a_x0;
            if i_b < 0 || i_b >= nx_b {
                return;
            }
            let row_b = (i_b * ny_b) as usize;
            for (j_a, j_b) in (a_y0..j_end).zip(b_y0..b_y0 + (j_end - a_y0)) {
                if j_a < 0 || j_b < 0 || j_b >= ny_b {
                    continue;
                }
                let ia = j_a as usize;
                let ib = row_b + j_b as usize;
                if ia < body.len() && ib < b_flat.len() {
                    op.apply(&mut body[ia], b_flat[ib], factor);
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 2-D shape seen as a flat C-order buffer, which is what `apply_blocks`
    /// takes.  These tests call the **production** functions -- not a copy of
    /// their loops -- so a change to the kernel fails a test rather than
    /// silently diverging from it.
    pub fn flat(rows: usize, cols: usize, v: Vec<f32>) -> (Vec<f32>, i64, i64) {
        assert_eq!(rows * cols, v.len());
        (v, rows as i64, cols as i64)
    }

    #[test]
    fn add_applies_b_times_factor_over_the_given_edges() {
        let (mut a, nx, ny) = flat(2, 3, vec![1., 2., 3., 4., 5., 6.]);
        let (b, bx, by) = flat(2, 3, vec![10., 20., 30., 40., 50., 60.]);
        apply_blocks(
            &mut a, nx, ny, &b, bx, by,
            [0, 2, 0, 3], [0, 0, 0, 3], 2.0, &[0, 2], ArrayOp::Add,
        );
        assert_eq!(a, vec![21., 42., 63., 84., 105., 126.]);
    }

    #[test]
    fn the_window_origin_offsets_b_relative_to_a() {
        // a_x0 = 1 and b_x0 = 0, so row 1 of A pairs with row 0 of B
        let (mut a, nx, ny) = flat(2, 2, vec![0., 0., 0., 0.]);
        let (b, bx, by) = flat(2, 2, vec![1., 2., 3., 4.]);
        apply_blocks(
            &mut a, nx, ny, &b, bx, by,
            [1, 2, 0, 2], [0, 0, 0, 2], 1.0, &[1, 2], ArrayOp::Add,
        );
        assert_eq!(a, vec![0., 0., 1., 2.]);
    }

    #[test]
    fn blocks_partition_the_rows_so_every_row_is_touched_once() {
        // three blocks over four rows: no row may be skipped or done twice
        let (mut a, nx, ny) = flat(4, 2, vec![1.0; 8]);
        let (b, bx, by) = flat(4, 2, vec![1.0; 8]);
        apply_blocks(
            &mut a, nx, ny, &b, bx, by,
            [0, 4, 0, 2], [0, 0, 0, 2], 1.0, &[0, 2, 3, 4], ArrayOp::Add,
        );
        assert_eq!(a, vec![2.0; 8]);
    }

    #[test]
    fn prod_and_div_are_the_other_two_operations() {
        let (mut a, nx, ny) = flat(1, 2, vec![2., 4.]);
        let (b, bx, by) = flat(1, 2, vec![3., 5.]);
        apply_blocks(&mut a, nx, ny, &b, bx, by, [0, 1, 0, 2], [0, 0, 0, 2], 2.0,
                     &[0, 1], ArrayOp::Prod);
        assert_eq!(a, vec![12., 40.]);
        apply_blocks(&mut a, nx, ny, &b, bx, by, [0, 1, 0, 2], [0, 0, 0, 2], 2.0,
                     &[0, 1], ArrayOp::Div);
        assert_eq!(a, vec![2., 4.]);
    }

    #[test]
    fn a_y_edge_beyond_the_array_is_clamped_not_read_past_the_end() {
        // the C++ loops j_a to a_y1 without clamping and reads out of bounds;
        // this port clamps.  Behaviour that was undefined before is now pinned.
        let (mut a, nx, ny) = flat(2, 2, vec![1., 1., 1., 1.]);
        let (b, bx, by) = flat(2, 2, vec![1., 1., 1., 1.]);
        apply_blocks(
            &mut a, nx, ny, &b, bx, by,
            [0, 2, 0, 99], [0, 0, 0, 99], 1.0, &[0, 2], ArrayOp::Add,
        );
        assert_eq!(a, vec![2.0; 4]);
    }
}
