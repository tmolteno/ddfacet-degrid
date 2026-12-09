//! DDFacet's degrid entry points, with the row semaphores (DDFacet#191).
//!
//! The kernel is `ddfacet_degrid`'s ([`degrid::degridder`]) and never locks: that is the
//! entry for a caller whose `vis` is private to the call, and the one killMS's native model
//! kernel calls.  DDFacet's own paths share `vis` between workers, so they come through
//! [`degridder_rows`]: the same kernel with the row semaphore around every row's update
//! ([`degrid::degridder_row_locked`], the locks from `sem::lock_set`).  The lock orders
//! writers and does not change what one writer computes, so the two entries give the same
//! bits -- pinned here by `tests::the_locked_and_unlocked_entries_agree_bit_for_bit` and,
//! through Python, by `Tests/FastUnitTests/TestDegridLockParity.py`.

use crate::degrid::{self, DegridArgs};
use crate::jones::JonesParams;

/// [`degrid::degridder`] under DDFacet's row semaphores: one lock per row, around its whole
/// channel loop, for a `vis` that other writers may reach while the call runs.
pub fn degridder_rows(
    a: &mut DegridArgs<'_>,
    jones: Option<JonesParams<'_>>,
) -> Result<(), String> {
    degrid::degridder_row_locked(a, jones, crate::sem::lock_set)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stokes::{CorrFormat, OutStokes};
    use crate::testutil::*;
    use num_complex::Complex32;

    /// Degrade once into `vis` under the row semaphores; the set must already be installed.
    fn run_degrid(f: &KernelFixture, cf: &CfSet, cfc: &CfSet, grid: &[Complex32],
                  vis: &mut [Complex32], mapping: &[i32]) -> Result<(), String> {
        let cf_refs = cf.refs();
        let cfc_refs = cfc.refs();
        let mut args = f.degrid_args(&cf_refs, &cfc_refs, &cf.sides, &cfc.sides,
                                     grid, vis, mapping);
        degridder_rows(&mut args, None)
    }

    #[test]
    fn overs_below_one_is_refused_before_any_semaphore_is_checked() {
        let f = KernelFixture::centre(1, 1);
        let cf = CfSet::one(f.cf_side(), 1.0, 0.0);
        let cfc = CfSet::one(f.cf_side(), 1.0, 0.0);
        let grid = centre_delta(&f, 1.0, 0.0);
        let mut vis = vec![Complex32::new(0.0, 0.0); f.vis_len()];
        let mapping = build_mapping(1, 1, 1);
        let mut bad = f.clone();
        bad.overs = 0;
        let cf_refs = cf.refs();
        let cfc_refs = cfc.refs();
        let mut args = bad.degrid_args(&cf_refs, &cfc_refs, &cf.sides, &cfc.sides,
                                       &grid, &mut vis, &mapping);
        let e = degridder_rows(&mut args, None).unwrap_err();
        assert!(e.contains("OverS"), "unhelpful error: {}", e);
    }

    #[test]
    fn no_semaphores_installed_is_refused() {
        let _g = sem_guard();
        crate::sem::delete_semaphores();
        let f = KernelFixture::centre(1, 1);
        let cf = CfSet::one(f.cf_side(), 1.0, 0.0);
        let cfc = CfSet::one(f.cf_side(), 1.0, 0.0);
        let grid = centre_delta(&f, 1.0, 0.0);
        let mut vis = vec![Complex32::new(0.0, 0.0); f.vis_len()];
        let mapping = build_mapping(1, 1, 1);
        let e = run_degrid(&f, &cf, &cfc, &grid, &mut vis, &mapping).unwrap_err();
        assert!(e.contains("semaphores not initialised"), "unhelpful error: {}", e);
    }

    #[test]
    fn the_round_trip_is_model_times_cf_squared() {
        // gridder(model) deposits `model * cf`; degridder reads `cell * cf`, so a
        // full round trip predicts `model * cf * cf`.  Pinned with CF != 1 so the
        // two kernels cannot both be wrong in a way that cancels.
        let _g = sem_guard();
        crate::sem::set_semaphores(sem_names(1)).expect("sem");
        let f = KernelFixture::centre(1, 1);
        let cf = CfSet::one(f.cf_side(), 0.5, 0.0);
        let cfc = CfSet::one(f.cf_side(), 0.5, 0.0);
        let model = vec![
            Complex32::new(1.0, 0.0),
            Complex32::new(0.0, 0.0),
            Complex32::new(0.0, 0.0),
            Complex32::new(1.0, 0.0),
        ];
        let cfg_refs = cf.refs();
        let cfc_refs = cfc.refs();
        let mut sumwt = vec![0.0; 1];
        let flags = unflagged(1, 1, 4);
        let weights = unit_weights(1, 1);
        let mapping = build_mapping(1, 1, 1);
        let mut grid = vec![Complex32::new(0.0, 0.0); f.grid_len()];
        {
            let mut args = f.grid_args(&cfg_refs, &cfc_refs, &cf.sides, &cfc.sides,
                                       &mut grid, &model, &flags, &weights, &mut sumwt,
                                       false, &mapping, &[]);
            crate::gridkernel::gridder(&mut args, None).expect("gridder");
        }
        let mut vis = vec![Complex32::new(0.0, 0.0); 4];
        run_degrid(&f, &cf, &cfc, &grid, &mut vis, &mapping).expect("degridder");
        // model * cf * cf = 1 * 0.25, subtracted from both diagonals
        assert_eq!(vis[0], Complex32::new(-0.25, 0.0));
        assert_eq!(vis[3], Complex32::new(-0.25, 0.0));
        crate::sem::delete_semaphores();
    }

    #[test]
    fn a_unit_cf_round_trip_recovers_the_model_exactly() {
        // gridder(model) then degridder(...) with CF = 1 is the identity: the
        // degrid predict equals the model visibility, up to float store.
        let _g = sem_guard();
        crate::sem::set_semaphores(sem_names(1)).expect("sem");
        let f = KernelFixture::centre(1, 1);
        let cf = CfSet::one(f.cf_side(), 1.0, 0.0);
        let cfc = CfSet::one(f.cf_side(), 1.0, 0.0);
        let model = vec![
            Complex32::new(1.0, 0.0),
            Complex32::new(0.0, 0.0),
            Complex32::new(0.0, 0.0),
            Complex32::new(1.0, 0.0),
        ];
        // grid it
        let cfg_refs = cf.refs();
        let cfc_refs = cfc.refs();
        let mut sumwt = vec![0.0; 1];
        let flags = unflagged(1, 1, 4);
        let weights = unit_weights(1, 1);
        let mapping = build_mapping(1, 1, 1);
        let mut grid = vec![Complex32::new(0.0, 0.0); f.grid_len()];
        {
            let mut args = f.grid_args(&cfg_refs, &cfc_refs, &cf.sides, &cfc.sides,
                                       &mut grid, &model, &flags, &weights, &mut sumwt,
                                       false, &mapping, &[]);
            crate::gridkernel::gridder(&mut args, None).expect("gridder");
        }
        // degrid it back into a zeroed vis: the predict is the negative of the
        // subtracted model, exactly
        let mut vis = vec![Complex32::new(0.0, 0.0); 4];
        run_degrid(&f, &cf, &cfc, &grid, &mut vis, &mapping).expect("degridder");
        assert_eq!(vis[0], Complex32::new(-1.0, 0.0));
        assert_eq!(vis[3], Complex32::new(-1.0, 0.0));
        assert_eq!(vis[1], Complex32::new(0.0, 0.0));
        assert_eq!(vis[2], Complex32::new(0.0, 0.0));
        crate::sem::delete_semaphores();
    }

    /// Every (real, imaginary) pair as its bits, so signed zeros and NaNs compare exactly.
    fn bits(v: &[Complex32]) -> Vec<[u32; 2]> {
        v.iter().map(|c| [c.re.to_bits(), c.im.to_bits()]).collect()
    }

    /// One degrid, as plain data the caller owns: the kernel's inputs, plus the two it may
    /// add (the spectral-basis weights, the decorrelation).
    struct Case<'a> {
        f: &'a KernelFixture,
        cf: &'a CfSet,
        cfc: &'a CfSet,
        grid: &'a [Complex32],
        mapping: &'a [i32],
        basis: Option<degrid::BasisWeights<'a>>,
        smear: Option<crate::corr::LSmearing<&'a [f64]>>,
    }

    /// One degrid through both entries on the same inputs, `vis` starting at zero: the
    /// locked entry under an installed set, then -- with the set taken away -- the unlocked
    /// one, so an unlocked kernel that reached for a lock would fail here.  The caller holds
    /// the semaphore guard; no set is left installed.
    fn both_entries(case: &Case<'_>) -> (Vec<Complex32>, Vec<Complex32>) {
        fn one(case: &Case<'_>, locked: bool) -> Vec<Complex32> {
            let Case { f, cf, cfc, grid, mapping, basis, smear } = *case;
            let (cf_refs, cfc_refs) = (cf.refs(), cfc.refs());
            let mut vis = vec![Complex32::new(0.0, 0.0); f.vis_len()];
            let mut args = f.degrid_args(&cf_refs, &cfc_refs, &cf.sides, &cfc.sides,
                                         grid, &mut vis, mapping);
            args.basis = basis;
            args.l_smearing = smear;
            if locked {
                degridder_rows(&mut args, None).expect("locked entry");
            } else {
                degrid::degridder(&mut args, None).expect("unlocked entry");
            }
            vis
        }

        crate::sem::set_semaphores(sem_names(2)).expect("sem");
        let locked = one(case, true);
        crate::sem::delete_semaphores();
        assert!(!crate::sem::initialized());
        let unlocked = one(case, false);
        assert!(!crate::sem::initialized());
        (locked, unlocked)
    }

    /// DDFacet's locked entry and the unlocked one killMS calls are one kernel: for a band
    /// grid, a spectral-basis grid with per-band weights and one with per-channel weights,
    /// with two- and four-correlation data and decorrelation on, the bits are the same and
    /// the unlocked entry runs with no semaphore set installed.  The property the C-ABI
    /// table used to be checked for (`TestDegridCapi`).
    #[test]
    fn the_locked_and_unlocked_entries_agree_bit_for_bit() {
        let _g = sem_guard();
        let uvw_dt: Vec<f64> = (0..3 * 3).map(|k| 0.1 * (k as f64 + 1.0)).collect();
        let smear = Some((&uvw_dt[..], 8.0, 0.0, true, false, 0.05, 0.0));

        // four correlations, IQUV, a CF of support 3, distinct uvw per row
        let mut f = KernelFixture::centre(3, 4);
        f.n_grid_pol = 4;
        f.out_stokes = OutStokes::IQUV;
        f.support = 3;
        f.uvw = (0..9).map(|k| (k as f64 * 37.0 + 11.0) % 200.0 - 100.0).collect();
        f.incr_u = 2.0e-8;
        f.incr_v = 2.0e-8;
        let cf = CfSet::one(f.cf_side(), 0.5, 0.25);
        let cfc = CfSet::one(f.cf_side(), 0.5, -0.25);
        let mut seed = 4242u64;
        let plane = f.n_grid_pol * f.n_grid_x * f.n_grid_y;
        let band: Vec<Complex32> = (0..f.n_grid_chan * plane)
            .map(|_| Complex32::new(lcg(&mut seed), lcg(&mut seed)))
            .collect();
        let mapping = build_mapping(f.n_rows, f.n_chan, 1);

        let (locked, unlocked) = both_entries(&Case {
            f: &f, cf: &cf, cfc: &cfc, grid: &band, mapping: &mapping, basis: None, smear,
        });
        assert!(unlocked.iter().any(|v| v.norm() > 0.0), "nothing was subtracted: the test would prove nothing");
        assert_eq!(bits(&locked), bits(&unlocked), "band grid, IQUV, four correlations, decorrelated");

        // two correlations, I
        let mut f2 = KernelFixture::centre(3, 4);
        f2.n_corr = 2;
        f2.corr_format = CorrFormat::Linear2;
        f2.out_stokes = OutStokes::I;
        f2.uvw = f.uvw.clone();
        f2.incr_u = 2.0e-8;
        f2.incr_v = 2.0e-8;
        let (locked, unlocked) = both_entries(&Case {
            f: &f2, cf: &cf, cfc: &cfc, grid: &band, mapping: &mapping, basis: None, smear: None,
        });
        assert!(unlocked.iter().any(|v| v.norm() > 0.0));
        assert_eq!(bits(&locked), bits(&unlocked), "band grid, I, two correlations");

        // spectral basis: three planes, weighted per band, then per channel
        let nb = 3;
        let basis: Vec<Complex32> = (0..nb * plane)
            .map(|_| Complex32::new(lcg(&mut seed), lcg(&mut seed)))
            .collect();
        let w_band: Vec<f64> = (0..f.n_grid_chan * nb).map(|_| lcg(&mut seed) as f64 * 3.0).collect();
        let w_chan: Vec<f64> = (0..f.n_chan * nb).map(|_| lcg(&mut seed) as f64 * 3.0).collect();
        let mut fb = f.clone();
        fb.n_grid_chan = nb;
        let (locked, unlocked) = both_entries(&Case {
            f: &fb, cf: &cf, cfc: &cfc, grid: &basis, mapping: &mapping, smear,
            basis: Some(degrid::BasisWeights { weights: &w_band, n_basis: nb, per_chan: false }),
        });
        assert!(unlocked.iter().any(|v| v.norm() > 0.0));
        assert_eq!(bits(&locked), bits(&unlocked), "basis grid, per-band weights");

        let (locked, unlocked) = both_entries(&Case {
            f: &fb, cf: &cf, cfc: &cfc, grid: &basis, mapping: &mapping, smear: None,
            basis: Some(degrid::BasisWeights { weights: &w_chan, n_basis: nb, per_chan: true }),
        });
        assert!(unlocked.iter().any(|v| v.norm() > 0.0));
        assert_eq!(bits(&locked), bits(&unlocked), "basis grid, per-channel weights");
    }
}
