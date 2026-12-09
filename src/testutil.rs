//! Test fixtures of the kernel modules, shared with `ddfacet-gridder`'s tests.
//!
//! Behind the `testutil` feature: compiled for this crate's own tests, and for
//! `ddfacet-gridder`'s (a dev-dependency enables it), which need the same geometry for its
//! gridding tests.  Not part of any published build.
//!
//! Everything here is test material: the kernel tests share one small, hand-built geometry
//! and one block-map encoder, so two tests can never disagree about what the fixture is.

use crate::stokes::{CorrFormat, OutStokes};
use num_complex::Complex32;

/// Encode the block map the kernel decoders read (`blockmap.rs`).
///
/// Getting this wrong makes every block silently `continue`, and a benchmark or known-answer
/// test then measures nothing -- the encoder and the geometry builder are shared precisely so
/// the kernel tests can never disagree about what the fixture is.
pub fn build_mapping(n_rows: usize, n_chan: usize, block_rows: usize) -> Vec<i32> {
    mapping_from_blocks(&(0..n_rows).step_by(block_rows).map(|first| {
        let last = (first + block_rows).min(n_rows);
        (0, n_chan, (first..last).map(|r| r as i32).collect())
    }).collect::<Vec<_>>())
}

/// Encode blocks given `(ch_start, ch_end, rows)` triples, so a test can build a deliberately
/// out-of-range channel block or an absurd row word.
pub fn mapping_from_blocks(blocks: &[(usize, usize, Vec<i32>)]) -> Vec<i32> {
    let mut buf: Vec<i32> = vec![blocks.len() as i32, 0];
    for (_, _, rows) in blocks {
        buf.push(rows.len() as i32 + 2); // +2 for chStart/chEnd
    }
    for (ch_start, ch_end, rows) in blocks {
        buf.push(*ch_start as i32);
        buf.push(*ch_end as i32);
        buf.extend_from_slice(rows);
    }
    buf
}

/// One CF plane of side `n_conv`, filled with a constant complex value.
pub fn const_cf(n_conv: usize, re: f32, im: f32) -> Vec<Complex32> {
    vec![Complex32::new(re, im); n_conv * n_conv]
}

/// A CF set the kernels read as `Vec<&[Complex32]>` plus the per-plane sides.
pub struct CfSet {
    pub planes: Vec<Vec<Complex32>>,
    pub sides: Vec<usize>,
}

impl CfSet {
    /// A single square plane of side `n_conv`, filled with `(re, im)`.
    pub fn one(n_conv: usize, re: f32, im: f32) -> CfSet {
        CfSet {
            planes: vec![const_cf(n_conv, re, im)],
            sides: vec![n_conv],
        }
    }

    /// The borrowed planes, in the order the kernels index them.
    pub fn refs(&self) -> Vec<&[Complex32]> {
        self.planes.iter().map(|p| p.as_slice()).collect()
    }
}

/// Small, deterministic geometry shared by the kernel tests.
///
/// Defaults: 32x32 grid, one grid channel/plane, one output Stokes (I), `overs = 2`,
/// `support = 1` (so the CF side is 2 and the kernel reads a single grid cell per block),
/// `w = 0` at centre, one W plane.  Every field is `pub` so a test can override exactly the
/// axis it probes and keep the others.
#[derive(Clone)]
pub struct KernelFixture {
    pub n_grid_chan: usize,
    pub n_grid_pol: usize,
    pub n_grid_x: usize,
    pub n_grid_y: usize,
    pub overs: i64,
    pub support: usize, // CF support in cells; the CF side is overs * support
    pub n_rows: usize,
    pub n_chan: usize,
    pub n_corr: usize,
    pub uvw: Vec<f64>,
    pub freqs: Vec<f64>,
    pub chan_mapping: Vec<i32>,
    pub wave_ref_wave: f64,
    pub wmax: f64,
    pub n_wplanes: f64,
    pub incr_u: f64,
    pub incr_v: f64,
    pub cu: f64,
    pub cv: f64,
    pub l0: f64,
    pub m0: f64,
    pub chan_equidistant: bool,
    pub corr_format: CorrFormat,
    pub out_stokes: OutStokes,
}

impl KernelFixture {
    /// The standard fixture: `n_rows` rows and `n_chan` channels, all visibilities
    /// un-flagged, grid/uvw zeroed, CFs and geometry aligned so the accumulated block lands
    /// exactly on the grid centre.
    pub fn centre(n_rows: usize, n_chan: usize) -> KernelFixture {
        KernelFixture {
            n_grid_chan: 1,
            n_grid_pol: 1,
            n_grid_x: 32,
            n_grid_y: 32,
            overs: 2,
            support: 1,
            n_rows,
            n_chan,
            n_corr: 4,
            uvw: vec![0.0; n_rows * 3],
            freqs: (0..n_chan).map(|c| 1.4e9 + 1.0e6 * c as f64).collect(),
            chan_mapping: vec![0; n_chan],
            wave_ref_wave: 1.0,
            wmax: 1.0,
            n_wplanes: 1.0,
            incr_u: 1.0e-6,
            incr_v: 1.0e-6,
            cu: 0.0,
            cv: 0.0,
            l0: 0.0,
            m0: 0.0,
            chan_equidistant: false,
            corr_format: CorrFormat::Linear4,
            out_stokes: OutStokes::I,
        }
    }

    /// The CF side the fixture's geometry reads: `overs * support`.
    pub fn cf_side(&self) -> usize {
        self.overs as usize * self.support
    }

    pub fn grid_len(&self) -> usize {
        self.n_grid_chan * self.n_grid_pol * self.n_grid_x * self.n_grid_y
    }

    pub fn vis_len(&self) -> usize {
        self.n_rows * self.n_chan * self.n_corr
    }

    /// The flat index of the grid cell the centre-facet block lands on (with `u = v = 0` this
    /// is always the grid centre, `offset_x/y`).
    pub fn centre_cell(&self) -> usize {
        let loc = self.n_grid_x / 2;
        loc * self.n_grid_x + loc
    }

    /// Build `DegridArgs` borrowing this fixture and the caller's buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn degrid_args<'a>(
        &'a self,
        cfs: &'a [&'a [Complex32]],
        cfs_conj: &'a [&'a [Complex32]],
        cf_sides: &'a [usize],
        cf_conj_sides: &'a [usize],
        grid: &'a [Complex32],
        vis: &'a mut [Complex32],
        mapping: &'a [i32],
    ) -> crate::degrid::DegridArgs<'a> {
        crate::degrid::DegridArgs {
            // every block: these fixtures model a single call
            block_lo: 0,
            block_start: None,
            block_hi: usize::MAX,
            basis: None,
            grid,
            n_grid_chan: self.n_grid_chan,
            n_grid_pol: self.n_grid_pol,
            n_grid_x: self.n_grid_x,
            n_grid_y: self.n_grid_y,
            vis: crate::degrid::VisOut::new(vis),
            n_corr: self.n_corr,
            n_chan: self.n_chan,
            uvw: &self.uvw,
            n_rows: self.n_rows,
            cfs,
            cfs_conj,
            cf_sides,
            cf_conj_sides,
            wave_ref_wave: self.wave_ref_wave,
            wmax: self.wmax,
            n_wplanes: self.n_wplanes,
            overs: self.overs,
            incr_u: self.incr_u,
            incr_v: self.incr_v,
            cu: self.cu,
            cv: self.cv,
            l0: self.l0,
            m0: self.m0,
            chan_equidistant: self.chan_equidistant,
            freqs: &self.freqs,
            mapping,
            chan_mapping: &self.chan_mapping,
            l_smearing: None,
            corr_format: self.corr_format,
            out_stokes: self.out_stokes,
            n_pol: self.out_stokes.n_pol(),
        }
    }
}

/// A grid with a single value at the fixture's centre cell.
pub fn centre_delta(f: &KernelFixture, re: f32, im: f32) -> Vec<Complex32> {
    let mut g = vec![Complex32::new(0.0, 0.0); f.grid_len()];
    g[f.centre_cell()] = Complex32::new(re, im);
    g
}

/// Deterministic pseudo-random values in [-1, 1) (no rand dependency).
pub fn lcg(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

/// A convenience: all of the fixture's rows un-flagged.
pub fn unflagged(n_rows: usize, n_chan: usize, n_corr: usize) -> Vec<bool> {
    vec![false; n_rows * n_chan * n_corr]
}

/// Unit weights for every (row, channel).
pub fn unit_weights(n_rows: usize, n_chan: usize) -> Vec<f32> {
    vec![1.0; n_rows * n_chan]
}

// From ddfacet-gridder's testutil: the semaphore-install serialisation and the
// gridding kernel's GridArgs builder (DDFacet#191, moved here with the kernels).


/// The single serialisation point for every test that installs the
/// process-global semaphore set.
pub static SEM_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Take the semaphore-install guard.  A poisoned lock means some other test
/// failed while holding it; that is not a reason for every later test to fail
/// too, so the poisoned lock is recovered rather than propagated.
pub fn sem_guard() -> std::sync::MutexGuard<'static, ()> {
    SEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// `n` pid-unique semaphore names, so a test's `pySetSemaphores` equivalent
/// never collides with another test binary's.
pub fn sem_names(n: usize) -> Vec<String> {
    let prefix = format!("/ddf_test_{}", std::process::id());
    (0..n).map(|i| format!("{}_{}", prefix, i)).collect()
}

/// The gridding-kernel side of the kernel crate's `KernelFixture`: its `GridArgs` builder.
///
/// A trait rather than another `impl` block because the fixture is the kernel crate's type.
/// Every kernel test does `use crate::testutil::*`, so `f.grid_args(..)` reads as it always
/// did.
///
/// Build `GridArgs` borrowing this fixture's uvw/freqs/chan-mapping and the
/// caller's buffers.  `cfs`/`cfs_conj` and their side lists come from the
/// caller (`CfSet::refs()` + `&cf_set.sides`), so they outlive the args.
pub trait GridArgsExt<'a, T: crate::gridkernel::Cell> {
    #[allow(clippy::too_many_arguments)]
    fn grid_args(
        &'a self,
        cfs: &'a [&'a [Complex32]],
        cfs_conj: &'a [&'a [Complex32]],
        cf_sides: &'a [usize],
        cf_conj_sides: &'a [usize],
        grid: &'a mut [T],
        vis: &'a [Complex32],
        flags: &'a [bool],
        weights: &'a [f32],
        sumwt: &'a mut [f64],
        dopsf: bool,
        mapping: &'a [i32],
        sparsification: &'a [bool],
    ) -> crate::gridkernel::GridArgs<'a, T>;
}

impl<'a, T: crate::gridkernel::Cell> GridArgsExt<'a, T> for KernelFixture {
    fn grid_args(
        &'a self,
        cfs: &'a [&'a [Complex32]],
        cfs_conj: &'a [&'a [Complex32]],
        cf_sides: &'a [usize],
        cf_conj_sides: &'a [usize],
        grid: &'a mut [T],
        vis: &'a [Complex32],
        flags: &'a [bool],
        weights: &'a [f32],
        sumwt: &'a mut [f64],
        dopsf: bool,
        mapping: &'a [i32],
        sparsification: &'a [bool],
    ) -> crate::gridkernel::GridArgs<'a, T> {
        crate::gridkernel::GridArgs {
            grid,
            n_grid_chan: self.n_grid_chan,
            n_grid_pol: self.n_grid_pol,
            n_grid_x: self.n_grid_x,
            n_grid_y: self.n_grid_y,
            vis,
            n_corr: self.n_corr,
            n_chan: self.n_chan,
            uvw: &self.uvw,
            flags,
            weights,
            sumwt,
            dopsf,
            cfs,
            cfs_conj,
            cf_sides,
            cf_conj_sides,
            wave_ref_wave: self.wave_ref_wave,
            wmax: self.wmax,
            n_wplanes: self.n_wplanes,
            overs: self.overs,
            incr_u: self.incr_u,
            incr_v: self.incr_v,
            cu: self.cu,
            cv: self.cv,
            l0: self.l0,
            m0: self.m0,
            chan_equidistant: self.chan_equidistant,
            freqs: &self.freqs,
            mapping,
            sparsification,
            chan_mapping: &self.chan_mapping,
            l_smearing: None,
            corr_format: self.corr_format,
            out_stokes: self.out_stokes,
        }
    }
}
