//! A facet's W planes as one packed buffer (DDFacet#88).
//!
//! Python keeps each facet's convolution functions in one complex array,
//! `NpShared.PackListSquareMatrix`: `[N, side_0 .. side_{N-1}, plane_0 .., plane_{N-1}]`, the
//! counts and sides stored as real parts, each plane its `side x side` values raveled in C
//! order.  `ModCF` makes the `N = 2 * Nw` planes the forward list (the first `Nw`) and the
//! conjugate list (the next `Nw`).
//!
//! A batch task used to carry those as two Python lists of `Nw` views, and the batch entries
//! extracted, checked and borrowed every view of every task, every chunk -- 200 per facet at
//! `Nw = 100`, though they are all views of the one buffer.  This reads the header once and
//! gives back where each plane lies in it, so the caller borrows one buffer per facet and slices
//! it.  The result is the same `(slice, side)` pairs the list form produced, in the same order,
//! so the kernels do not change.

use num_complex::Complex32;

/// Where each of the `N` planes of a packed buffer lies: `(first element, side)`, in order.
///
/// Refuses a buffer whose header is not one `PackListSquareMatrix` could have written: an
/// empty buffer, an `N` that is not a positive even integer (the planes are a forward half and
/// a conjugate half), a side that is not a positive integer, or sizes that do not add up to the
/// buffer's length.  A buffer that is long enough but not exact is refused too: trailing
/// elements mean the header and the data disagree about what was packed.
pub fn plane_spans(buf: &[Complex32]) -> Result<Vec<(usize, usize)>, String> {
    let int_of = |what: &str, v: f32| -> Result<usize, String> {
        if !v.is_finite() || v < 0.0 || v.fract() != 0.0 {
            return Err(format!("packed W planes: {} is {}, not a non-negative integer", what, v));
        }
        Ok(v as usize)
    };
    let first = buf
        .first()
        .ok_or_else(|| "packed W planes: the buffer is empty".to_string())?;
    let n = int_of("the plane count", first.re)?;
    if n == 0 || n % 2 != 0 {
        return Err(format!(
            "packed W planes: the plane count is {}, but it must be a positive even number \
             (a forward half and a conjugate half)",
            n
        ));
    }
    // checked, so a corrupt count is an error and not a huge allocation or an overflow
    let header = n
        .checked_add(1)
        .filter(|h| *h <= buf.len())
        .ok_or_else(|| {
            format!(
                "packed W planes: the header claims {} planes but the buffer has only {} elements",
                n,
                buf.len()
            )
        })?;
    let mut spans = Vec::with_capacity(n);
    let mut at = header;
    for i in 0..n {
        let side = int_of(&format!("the side of plane {}", i), buf[1 + i].re)?;
        if side == 0 {
            return Err(format!("packed W planes: plane {} has side 0", i));
        }
        let len = side
            .checked_mul(side)
            .and_then(|l| at.checked_add(l).map(|end| (l, end)))
            .filter(|(_, end)| *end <= buf.len())
            .ok_or_else(|| {
                format!(
                    "packed W planes: plane {} (side {}) runs past the end of the buffer \
                     ({} elements)",
                    i,
                    side,
                    buf.len()
                )
            })?;
        spans.push((at, side));
        at = len.1;
    }
    if at != buf.len() {
        return Err(format!(
            "packed W planes: the header accounts for {} elements but the buffer has {}",
            at,
            buf.len()
        ));
    }
    Ok(spans)
}

/// The planes of a packed buffer as the slices and sides the kernels take: `(planes, sides)`,
/// all `N` of them in packed order.  The first `N/2` are the forward list, the rest the
/// conjugate list.
pub fn planes(buf: &[Complex32]) -> Result<(Vec<&[Complex32]>, Vec<usize>), String> {
    let spans = plane_spans(buf)?;
    let slices = spans
        .iter()
        .map(|&(at, side)| &buf[at..at + side * side])
        .collect();
    Ok((slices, spans.iter().map(|&(_, side)| side).collect()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A packed buffer exactly as `PackListSquareMatrix` lays it out.
    pub fn pack(planes: &[Vec<Complex32>], sides: &[usize]) -> Vec<Complex32> {
        let mut b = vec![Complex32::new(planes.len() as f32, 0.0)];
        b.extend(sides.iter().map(|s| Complex32::new(*s as f32, 0.0)));
        for p in planes {
            b.extend(p.iter().copied());
        }
        b
    }

    /// `n` planes with different sides and distinct values everywhere.
    pub fn varied_planes(n: usize) -> (Vec<Vec<Complex32>>, Vec<usize>) {
        let sides: Vec<usize> = (0..n).map(|i| 2 * (1 + i % 3)).collect();
        let planes = sides
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                (0..s * s)
                    .map(|k| Complex32::new(i as f32 + 0.25 * k as f32, -(k as f32) - 0.5))
                    .collect()
            })
            .collect();
        (planes, sides)
    }

    #[test]
    fn planes_of_different_sizes_come_back_in_order() {
        let (list, sides) = varied_planes(6);
        let buf = pack(&list, &sides);
        let (got, got_sides) = planes(&buf).expect("valid");
        assert_eq!(got_sides, sides);
        assert_eq!(got.len(), 6);
        for (g, l) in got.iter().zip(&list) {
            assert_eq!(*g, l.as_slice());
        }
    }

    fn refused(buf: &[Complex32]) -> String {
        plane_spans(buf).expect_err("must be refused")
    }

    #[test]
    fn an_empty_buffer_is_refused() {
        assert!(refused(&[]).contains("empty"));
    }

    #[test]
    fn an_odd_or_zero_plane_count_is_refused() {
        let (list, sides) = varied_planes(3);
        assert!(refused(&pack(&list, &sides)).contains("even"));
        assert!(refused(&[Complex32::new(0.0, 0.0)]).contains("even"));
    }

    #[test]
    fn a_non_integer_negative_or_nan_header_is_refused() {
        let (list, sides) = varied_planes(2);
        for bad in [2.5_f32, -2.0, f32::NAN, f32::INFINITY] {
            let mut b = pack(&list, &sides);
            b[0] = Complex32::new(bad, 0.0);
            assert!(refused(&b).contains("plane count"), "count {}", bad);
            let mut b = pack(&list, &sides);
            b[1] = Complex32::new(bad, 0.0);
            assert!(refused(&b).contains("side of plane 0"), "side {}", bad);
        }
    }

    #[test]
    fn a_count_larger_than_the_buffer_is_refused() {
        let mut b = vec![Complex32::new(0.0, 0.0); 4];
        b[0] = Complex32::new(1.0e9, 0.0);
        assert!(refused(&b).contains("only 4 elements"));
    }

    #[test]
    fn a_zero_side_is_refused() {
        let (list, sides) = varied_planes(2);
        let mut b = pack(&list, &sides);
        b[2] = Complex32::new(0.0, 0.0);
        assert!(refused(&b).contains("side 0"));
    }

    #[test]
    fn sizes_that_do_not_add_up_are_refused_either_way() {
        let (list, sides) = varied_planes(4);
        let b = pack(&list, &sides);
        let mut short = b.clone();
        short.pop();
        assert!(refused(&short).contains("past the end"));
        let mut long = b.clone();
        long.push(Complex32::new(1.0, 0.0));
        assert!(refused(&long).contains("accounts for"));
    }

    #[test]
    fn a_huge_side_does_not_overflow() {
        let mut b = vec![Complex32::new(0.0, 0.0); 3];
        b[0] = Complex32::new(2.0, 0.0);
        b[1] = Complex32::new(16_777_216.0, 0.0);
        b[2] = Complex32::new(1.0, 0.0);
        assert!(refused(&b).contains("past the end"));
    }

    /// The kernels' inputs from the packed form equal the list form's, and so do their outputs,
    /// bit for bit, on a small task whose rows use every W plane of both signs.  The planes
    /// differ in size and value, so a wrong offset, side or half changes the answer.
    #[test]
    fn the_kernels_give_the_same_bits_from_packed_planes_as_from_lists() {
        use crate::testutil::*;
        let _g = sem_guard();
        crate::sem::set_semaphores(sem_names(1)).expect("sem");
        let nw = 3;
        let (planes, sides) = varied_planes(2 * nw);
        let buf = pack(&planes, &sides);

        let mut f = KernelFixture::centre(5, 1);
        f.n_wplanes = nw as f64;
        f.wmax = (nw as f64 - 1.0) * f.freqs[0] / 299_792_458.0;
        // iwplane = 0, 1, 2 for w = 0, 0.5, 1 and 1, 2 for the negative signs
        for (row, w) in [0.0, 0.5, 1.0, -0.5, -1.0].iter().enumerate() {
            f.uvw[row * 3 + 2] = *w;
        }
        let mapping = build_mapping(5, 1, 1);
        let flags = unflagged(5, 1, 4);
        let weights = unit_weights(5, 1);
        let vis_in: Vec<Complex32> = (0..f.vis_len())
            .map(|k| Complex32::new(1.0 + 0.125 * k as f32, 0.5 - 0.0625 * k as f32))
            .collect();
        let model: Vec<Complex32> = (0..f.grid_len())
            .map(|k| Complex32::new((k % 7) as f32 + 1.0, (k % 5) as f32 - 2.0))
            .collect();

        // lists, as `Lcfs`/`LcfsConj` have always been built
        let (fwd, conj) = (planes[..nw].to_vec(), planes[nw..].to_vec());
        let lists = |p: &[Vec<Complex32>], s: &[usize]| CfSet { planes: p.to_vec(), sides: s.to_vec() };
        let (l_fwd, l_conj) = (lists(&fwd, &sides[..nw]), lists(&conj, &sides[nw..]));

        let (all, all_sides) = super::planes(&buf).expect("valid");
        let (p_fwd, p_conj) = (&all[..nw], &all[nw..]);
        assert_eq!(l_fwd.refs(), p_fwd, "forward planes");
        assert_eq!(l_conj.refs(), p_conj, "conjugate planes");

        // gridder: (forward, conjugate)
        let grid_with = |cf: &[&[Complex32]], cfc: &[&[Complex32]], s: &[usize], sc: &[usize]| {
            let mut grid = vec![Complex32::new(0.0, 0.0); f.grid_len()];
            let mut sumwt = vec![0.0; 1];
            let mut args = f.grid_args(cf, cfc, s, sc, &mut grid, &vis_in, &flags, &weights,
                                       &mut sumwt, false, &mapping, &[]);
            crate::gridkernel::gridder(&mut args, None).expect("gridder");
            grid
        };
        let from_lists = grid_with(&l_fwd.refs(), &l_conj.refs(), &l_fwd.sides, &l_conj.sides);
        let from_packed = grid_with(p_fwd, p_conj, &all_sides[..nw], &all_sides[nw..]);
        assert!(from_lists.iter().any(|c| c.re != 0.0 || c.im != 0.0));
        assert_eq!(from_lists, from_packed, "gridder output");

        // degridder: (conjugate, forward), as `get()` passes them
        let degrid_with = |cf: &[&[Complex32]], cfc: &[&[Complex32]], s: &[usize], sc: &[usize]| {
            let mut vis = vis_in.clone();
            let mut args = f.degrid_args(cf, cfc, s, sc, &model, &mut vis, &mapping);
            crate::degrid_rows::degridder_rows(&mut args, None).expect("degridder");
            vis
        };
        let from_lists = degrid_with(&l_conj.refs(), &l_fwd.refs(), &l_conj.sides, &l_fwd.sides);
        let from_packed = degrid_with(p_conj, p_fwd, &all_sides[nw..], &all_sides[..nw]);
        assert_ne!(from_lists, vis_in);
        assert_eq!(from_lists, from_packed, "degridder output");
        crate::sem::delete_semaphores();
    }
}
