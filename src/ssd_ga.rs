//! The SSD3 and SSD2 per-island genetic algorithms, GIL-free (DDFacet#56 Phases 3d and 3e).
//!
//! `ClassEvolveGA_SingleIsland.main` (SSD3) and `ClassEvolveGA.main` (SSD2) evolve, per island, a
//! population of `NParam x NPixParms` parameter arrays (`Poly0` = flux, `Poly1` = spectral
//! index, ...) against the island's dirty data.  They run on twelve island threads at once and
//! were the one piece of SSD that still held the GIL for most of its time (deap, numpy scalars,
//! one `GiveFitness` per individual).  This module is the same algorithm in one call that holds
//! the GIL only to borrow its arrays, so the island threads finally run in parallel.
//!
//! What it ports: `GA/algorithms.eaSimple` and `varAnd`; deap's `selTournament(tournsize=3)`,
//! `cxUniform(indpb=0.5)` and `selBest`; `ClassArrayMethodSSD.GiveFitness` (the `Chi2` and
//! `MinFlux` cost functions, `Matrix` convolution mode), `mutatePop`; `ClassMutate.mutGaussian`
//! and `MovePix`; `ClassParamMachine.ReinitPop` and `GiveModelArray` (the latter through
//! [`crate::spectral::build_poly_model_array`], reused, not copied).  Python keeps the island
//! fan-out, the construction of the convolution matrix and dirty arrays, `DeconvCLEAN`, the
//! `NGen == 0` path and the post-GA residual.
//!
//! # Two variants, one core
//!
//! The two machines share the operators, the mutation, the model plane and the convolution; a
//! [`Variant`] selects the three places where they differ:
//!
//! * **Fitness.**  SSD3: per-band `sqrt` of the residual and of its negative part, divided by a
//!   per-band variance.  SSD2: `-Chi2 * sum r^2 / var - 100 * sum_{Poly0 < 0} Poly0^2 / var`
//!   with one scalar variance, `MinFlux` always on and acting on the individual's own `Poly0`
//!   rather than on the residual.
//!   `SSDClean.FitnessForm = unified` (DDFacet#63) replaces both with [`fitness`]'s one form.
//! * **Initial population.**  SSD3: the pure models first and noise-free, the random linear
//!   combinations with `ReinitPop` noise with probability 0.5.  SSD2: `ReinitPop(PutNoise=True)`
//!   noises *every* individual of each of its lists except the list's first one (so the pure
//!   models other than the first are noisy, and the linear combinations always are).
//! * **Final selection.**  SSD3 also lets the init models (`final_candidates`) compete; SSD2
//!   selects from the final population only (the caller passes no candidates).
//!
//! # A faithful port
//!
//! The operators, probabilities and quirks are the Python's, so the acceptance gate compares like
//! with like.  The quirks kept (each is exercised by a unit test):
//!
//! * **Elitism:** `offspring[0]` is replaced, after crossover and mutation, by the previous
//!   generation's best (`selBest`, *first* maximum).
//! * **Tournament:** three aspirants drawn *with replacement*, the first maximum wins.
//! * **Crossover:** `cxUniform` on adjacent pairs `(i-1, i)`, `i = 1, 3, 5, ...`, each pair with
//!   probability `cxpb`; every gene of the flat individual (all params of all pixels) swaps
//!   independently with probability 0.5.
//! * **Mutation:** each offspring with probability `mutpb`; five types chosen by the normalised
//!   weights (flux, zero, move, scale, offset); the pixel-selection scheme is
//!   `sorted(set(int(rand * NNonZero)))`.  `MovePix` works on the island's *square* grid and
//!   **loses** the flux when the destination cell is not an island pixel.
//! * **`ReinitPop` noise**, the init-population layout with and without a previous best, and the
//!   final `selBest` over the candidates first, then the population.
//!
//! Two places where the Python is not what its comments or the toolbox suggest, and the port
//! follows the Python's *effective* behaviour:
//!
//! * `toolbox.register("mutate", ..., pFlux=0.2, p0=0.5, ...)` is never called: `varAnd` calls
//!   `mutatePop`, which passes `MutConfig = (0.5, 0.5, 0.5, 0.5, 0.5)`.  After normalisation the
//!   five mutation types are therefore **equiprobable** (0.2 each).  [`PY_MUT_WEIGHTS`] is that.
//! * `mutGaussian` type 0 draws one extra uniform per pixel (`iTypeParm`) it never uses.  It is
//!   not drawn here; the streams differ from Python's anyway.
//!
//! # RNG
//!
//! One [`GaRng`] per island call, used by one thread: the result is a pure function of the
//! inputs and the key, whatever the scheduling.
//!
//! * Generator: `rand_chacha::ChaCha8Rng` (through `rand_core::RngCore`); no `rand` or
//!   `rand_distr`.
//! * Key: the `u64` key words (Python passes e.g. `RandomSeed, iMajor, iIsland`, or
//!   `secrets.randbits(64)` words when no seed is set) are absorbed into a SplitMix64 state
//!   (`state ^= word; splitmix64(&mut state)` per word, the state starting at 0), then four more
//!   SplitMix64 outputs, little-endian, fill the 32-byte ChaCha seed.
//! * Uniform `f64` in `[0, 1)`: `(next_u64() >> 11) * 2^-53`.
//! * Normal: Marsaglia's polar method (rejection on the unit disc), the second variate of each
//!   accepted pair cached for the next call.
//! * Integer draws are `int(uniform * n)`, as in the Python.
//!
//! The streams are *not* Python's (`ThreadRNG`); only the draw order inside Rust is fixed.
//!
//! # Arithmetic
//!
//! The genome is **`f64`**, as in Python (deap's `numpy.ndarray` individuals are built from Python
//! floats): crossover, mutation and `ReinitPop` noise accumulate in `f64`, and the individual is
//! cast to `f32` only to fill `GiveModelArray`'s `float32` `PolyArray` (a reusable scratch copy
//! per fitness call).  The init models and `best_indiv` come in as `f32` (what Python stores) and
//! are widened; the result goes out as `f64`.
//!
//! The model plane is `f32` (from `build_poly_model_array`, as the spectral port gives it).  The
//! convolution `conv[b, d] = sum_p CM[b, d, p] * model[b, p]` accumulates in **`f64`**, the
//! residual `r = dirty - conv` is **`f64`** (formed and consumed per data pixel, never stored),
//! and the fitness sums are `f64`.  Python does all of it in `f32` with BLAS summation orders;
//! bit parity is not a goal, parity to ~1e-5 relative is.  Where the model has few nonzero
//! pixels (the usual case) only the nonzero columns of `CM` are visited; the products with a
//! zero pixel are exactly zero, so this changes no bit of the dense sum other than its order.
//! A NaN fitness is stored as `-inf` (the Python raises), so it can never win a selection.
//!
//! # Safety
//!
//! Safe Rust throughout; the inputs are borrowed slices tied to the numpy buffers by a lifetime,
//! lengths validated up front.  The `#[pyfunction]`s follow the crate's "parse under the GIL,
//! work outside it" split: slices are extracted and validated while the GIL is held, then the
//! whole evolution runs inside `py.detach`.


use std::ops::Deref;
use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};

use crate::spectral::{build_poly_model_array, ModelArrayPlan};


/// `MutConfig` as `varAnd` really passes it (`(pFlux, p0, pMove, pScale, pOffset)`): equal
/// weights, hence equiprobable mutation types.  See the module docs.
pub const PY_MUT_WEIGHTS: [f64; 5] = [0.5, 0.5, 0.5, 0.5, 0.5];

/// Which island GA this is: the places where they differ are listed in the module docs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    Ssd2,
    Ssd3,
}

impl Variant {
    /// `"SSD2"` or `"SSD3"`, the `variant` argument of the Python entry points.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "SSD2" => Ok(Variant::Ssd2),
            "SSD3" => Ok(Variant::Ssd3),
            _ => Err(format!("variant must be \"SSD2\" or \"SSD3\", got {name:?}")),
        }
    }
}

/// `SSDClean.FitnessForm` (DDFacet#63): which fitness the variant maximises.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FitnessForm {
    /// Each variant's own fitness, as upstream wrote it.
    #[default]
    Upstream,
    /// One fitness for both variants (see [`fitness`]).
    Unified,
}

impl FitnessForm {
    /// `"upstream"` or `"unified"`, the `fitness_form` argument of the Python entry points.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "upstream" => Ok(FitnessForm::Upstream),
            "unified" => Ok(FitnessForm::Unified),
            _ => Err(format!("fitness_form must be \"upstream\" or \"unified\", got {name:?}")),
        }
    }
}

/// SSD2's `WeightMaxFunc["MinFlux"]`, applied whatever `SSDCostFunc` says.
pub const SSD2_MIN_FLUX_WEIGHT: f64 = 100.0;

/// `ClassMutate.MovePix`'s neighbour offsets (`np.mgrid[-1:1:3j, -1:1:3j]` flattened, centre
/// dropped).
pub const DX: [i64; 8] = [-1, -1, -1, 0, 0, 1, 1, 1];
pub const DY: [i64; 8] = [-1, 0, 1, -1, 1, -1, 0, 1];

// ---------------------------------------------------------------------------------------------
// RNG
// ---------------------------------------------------------------------------------------------

/// One step of SplitMix64 (Vigna): advance `state`, return the mixed output.
pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The island's generator: ChaCha8 seeded from the key words, with the draws the GA needs.
pub struct GaRng {
    inner: ChaCha8Rng,
    /// The second variate of the last Marsaglia pair.
    spare: Option<f64>,
}

impl GaRng {
    /// Seed from the key words (see the module docs).  Any number of words, including none.
    pub fn from_key(words: &[u64]) -> Self {
        let mut state = 0u64;
        for &w in words {
            state ^= w;
            splitmix64(&mut state);
        }
        let mut seed = [0u8; 32];
        for chunk in seed.as_chunks_mut::<8>().0.iter_mut() {
            chunk.copy_from_slice(&splitmix64(&mut state).to_le_bytes());
        }
        GaRng { inner: ChaCha8Rng::from_seed(seed), spare: None }
    }

    /// Uniform `f64` in `[0, 1)`.
    pub fn uniform(&mut self) -> f64 {
        (self.inner.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Standard normal, Marsaglia polar.
    pub fn normal(&mut self) -> f64 {
        if let Some(z) = self.spare.take() {
            return z;
        }
        loop {
            let u = 2.0 * self.uniform() - 1.0;
            let v = 2.0 * self.uniform() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                let f = (-2.0 * s.ln() / s).sqrt();
                self.spare = Some(v * f);
                return u * f;
            }
        }
    }

    /// `int(uniform * n)`, i.e. Python's `random.choice` / `int(rand * n)` index; `n > 0`.
    pub fn below(&mut self, n: usize) -> usize {
        ((self.uniform() * n as f64) as usize).min(n.saturating_sub(1))
    }
}

// ---------------------------------------------------------------------------------------------
// Problem definition
// ---------------------------------------------------------------------------------------------

/// The island's arrays, borrowed from the caller (numpy buffers).
///
/// An individual is a flat `nparam * nparm` `f32` array, row-major `(nparam, nparm)`: row `k` is
/// `Poly k`.  Only `SolvePars = Poly0..Poly{norder-1}` is supported, so `nparam == norder` and
/// the poly slice of order `k` is row `k`.
pub struct GaArrays<'a> {
    pub variant: Variant,
    /// `(nband, ndata, nparm)` `f32`, row-major: the convolution matrix `CM[:, 0]`.
    pub cm: &'a [f32],
    /// `(nband, ndata)` `f32`: `DirtyArray[:, 0, :]`.
    pub dirty: &'a [f32],
    /// `(nparm,)` `f32`: `DirtyArrayParmsMean`, used by the flux mutation.
    pub dirty_parms_mean: &'a [f32],
    /// `PixVariance` as `f64`.  SSD3 and `Unified`: `(nband,)`, zeros treated as 1.  SSD2
    /// `Upstream`: one scalar (`RMS^2`), used as is.
    pub pix_var: &'a [f64],
    // The spectral plan pieces (see `spectral::ModelArrayPlan`).
    pub freqs: &'a [f64],
    pub freq_offsets: &'a [i32],
    pub ref_freq: f64,
    pub beam: &'a [f64],
    pub beam_weight_sq_sum: &'a [f64],
    pub mean_jones_band: &'a [f64],
    /// `(nparm, 2)` `i32`, interleaved: pixel coordinates of `ListPixParms`, for `MovePix`'s
    /// square grid.
    pub pix_xy: &'a [i32],
    pub nparam: usize,
    pub norder: usize,
    pub nparm: usize,
    pub ndata: usize,
    pub nband: usize,
    /// `Chi2` in `SSDCostFunc`.
    pub cost_chi2: bool,
    /// `MinFlux` in `SSDCostFunc`.  Ignored by SSD2 under [`FitnessForm::Upstream`], where
    /// `MinFlux` is always on.
    pub cost_min_flux: bool,
    /// `SSDClean.FitnessForm`.
    pub form: FitnessForm,
    /// `SSDClean.MinFluxWeight`: the weight of the `MinFlux` term under [`FitnessForm::Unified`].
    pub min_flux_weight: f64,
}

/// The island's square `Parms` grid (`ClassParamMachine.SetSquareGrid`): side `max(x span, y
/// span) + 1` made odd, origin `(xmin, ymin)`.
pub struct SquareGrid {
    pub side: usize,
    /// Per pixel, its `(i, j)` cell.
    pub cell_of_pix: Vec<(i64, i64)>,
    /// Per cell (`i * side + j`), the island pixel living there.  With duplicate coordinates the
    /// last pixel wins, as the Python's fancy-indexed assignment does.
    pub pix_of_cell: Vec<Option<u32>>,
}

impl SquareGrid {
    /// Build from interleaved `(x, y)` pixel coordinates.
    pub fn new(pix_xy: &[i32]) -> Result<Self, String> {
        if pix_xy.is_empty() || !pix_xy.len().is_multiple_of(2) {
            return Err(format!(
                "pix_parms must be (nparm, 2) with nparm > 0, got {} values",
                pix_xy.len()
            ));
        }
        let n = pix_xy.len() / 2;
        let xs = || pix_xy.iter().step_by(2).map(|&v| v as i64);
        let ys = || pix_xy.iter().skip(1).step_by(2).map(|&v| v as i64);
        let (xmin, xmax) = (xs().min().unwrap_or(0), xs().max().unwrap_or(0));
        let (ymin, ymax) = (ys().min().unwrap_or(0), ys().max().unwrap_or(0));
        let mut side = ((xmax - xmin + 1).max(ymax - ymin + 1)) as usize;
        if side.is_multiple_of(2) {
            side += 1;
        }
        if side > 16_384 {
            return Err(format!("pix_parms span a {side}-pixel square grid, which is not an island"));
        }
        let mut cell_of_pix = Vec::with_capacity(n);
        let mut pix_of_cell = vec![None; side * side];
        for (pix, (x, y)) in xs().zip(ys()).enumerate() {
            let (i, j) = (x - xmin, y - ymin);
            cell_of_pix.push((i, j));
            pix_of_cell[i as usize * side + j as usize] = Some(pix as u32);
        }
        Ok(SquareGrid { side, cell_of_pix, pix_of_cell })
    }

    /// The island pixel at cell `(i, j)`: `None` when outside the square (`Err`-like) is
    /// distinguished from inside-but-empty by the caller via [`Self::contains`].
    pub fn pixel_at(&self, i: i64, j: i64) -> Option<usize> {
        self.pix_of_cell[i as usize * self.side + j as usize].map(|p| p as usize)
    }

    pub fn contains(&self, i: i64, j: i64) -> bool {
        let s = self.side as i64;
        (0..s).contains(&i) && (0..s).contains(&j)
    }
}

/// A validated island: the borrowed arrays plus what is derived from them once.
pub struct GaProblem<'a> {
    pub arrays: GaArrays<'a>,
    pub grid: SquareGrid,
    /// `[0, 1, .., norder)`: the poly slice of order `k` is row `k`.
    poly_slices: Vec<i32>,
}

impl<'a> Deref for GaProblem<'a> {
    type Target = GaArrays<'a>;
    fn deref(&self) -> &GaArrays<'a> {
        &self.arrays
    }
}

impl<'a> GaProblem<'a> {
    /// Validate every length and build the square grid.  Errors name the argument.
    pub fn new(arrays: GaArrays<'a>) -> Result<Self, String> {
        let a = &arrays;
        if a.norder == 0 || a.nparam != a.norder {
            return Err(format!(
                "only SolvePars = Poly0..Poly{{n-1}} is supported: need nparam == norder > 0, got nparam={} norder={}",
                a.nparam, a.norder
            ));
        }
        if a.nband == 0 || a.ndata == 0 || a.nparm == 0 {
            return Err(format!(
                "nband, ndata and nparm must be positive, got {} {} {}",
                a.nband, a.ndata, a.nparm
            ));
        }
        let check = |name: &str, got: usize, want: usize, what: &str| {
            if got == want {
                Ok(())
            } else {
                Err(format!("{name} has {got} elements but {what} = {want}"))
            }
        };
        check("cm", a.cm.len(), a.nband * a.ndata * a.nparm, "nband * ndata * nparm")?;
        check("dirty", a.dirty.len(), a.nband * a.ndata, "nband * ndata")?;
        check("dirty_parms_mean", a.dirty_parms_mean.len(), a.nparm, "nparm")?;
        match (a.variant, a.form) {
            (Variant::Ssd2, FitnessForm::Upstream) => {
                check("pix_var", a.pix_var.len(), 1, "1 (one scalar variance)")?
            }
            _ => check("pix_var", a.pix_var.len(), a.nband, "nband")?,
        }
        check("pix_parms", a.pix_xy.len(), 2 * a.nparm, "2 * nparm")?;
        check("freq_offsets", a.freq_offsets.len(), a.nband + 1, "nband + 1")?;
        let grid = SquareGrid::new(a.pix_xy)?;
        let poly_slices: Vec<i32> = (0..a.norder as i32).collect();
        let problem = GaProblem { arrays, grid, poly_slices };
        // One model build on a zero individual surfaces every spectral-plan shape error here
        // (under the GIL, by name) rather than as a panic in the hot loop.
        let zero = vec![0.0f32; problem.nparam * problem.nparm];
        let mut out = vec![0.0f32; problem.nband * problem.nparm];
        build_poly_model_array(&problem.plan(&zero), &mut out)?;
        Ok(problem)
    }

    /// Length of one individual.
    pub fn indiv_len(&self) -> usize {
        self.nparam * self.nparm
    }

    pub fn plan<'p>(&'p self, v: &'p [f32]) -> ModelArrayPlan<'p> {
        ModelArrayPlan {
            v,
            poly_slices: &self.poly_slices,
            nparam: self.nparam,
            npix: self.nparm,
            freqs: self.freqs,
            freq_offsets: self.freq_offsets,
            ref_freq: self.ref_freq,
            beam: self.beam,
            beam_weight_sq_sum: self.beam_weight_sq_sum,
            mean_jones_band: self.mean_jones_band,
        }
    }
}

/// Starting points for the population, all flat `f32` in individual layout `(n, nparam, nparm)`.
pub struct GaInit<'a> {
    /// `(K, norder, nparm)`: the models the random linear combinations mix (`K >= 1`).  Python
    /// resolves the `GivePolyArrayMP(iTypeInit=0)` key quirk before the call.
    pub lincomb: &'a [f32],
    /// `(P, norder, nparm)`: the pure models, placed unchanged and noise-free first.
    pub pure: &'a [f32],
    /// `(C, norder, nparm)`: what `GiveInitPop` builds; compete for the final answer first.
    pub final_candidates: &'a [f32],
    /// The island's previous best, `nparam * nparm`; `None` or all zero means "no best".
    pub best: Option<&'a [f32]>,
}

/// GA parameters.
#[derive(Clone, Debug)]
pub struct GaConfig {
    pub ngen: usize,
    pub nindiv: usize,
    pub cxpb: f64,
    pub mutpb: f64,
    /// `(pFlux, p0, pMove, pScale, pOffset)`, normalised on use.
    pub mut_weights: [f64; 5],
}

impl GaConfig {
    /// `cxpb = 0.3`, `mutpb = 0.5` and the Python's effective mutation weights.
    pub fn new(ngen: usize, nindiv: usize) -> Self {
        GaConfig { ngen, nindiv, cxpb: 0.3, mutpb: 0.5, mut_weights: PY_MUT_WEIGHTS }
    }
}

// ---------------------------------------------------------------------------------------------
// Fitness
// ---------------------------------------------------------------------------------------------

/// Buffers reused across fitness calls: no allocation in the hot loop.
pub struct FitScratch {
    /// The individual cast to `f32` (`PolyArray` is `float32` in `GiveModelArray`).
    v32: Vec<f32>,
    model: Vec<f32>,
    nz: Vec<usize>,
    /// `effective_pix_var(p.pix_var)`, refilled by every `fitness` call.
    var: Vec<f64>,
}

impl FitScratch {
    pub fn new(p: &GaProblem) -> Self {
        FitScratch { v32: vec![0.0; p.indiv_len()], model: vec![0.0; p.nband * p.nparm], nz: Vec::with_capacity(p.nparm), var: Vec::with_capacity(p.nband) }
    }
}

/// A band is missing when its variance is at most this fraction of the median positive one.
pub const MISSING_BAND_REL: f64 = 1e-6;

/// Fill `out` with the per-band variances the fitness divides by.  A band is missing, its variance
/// replaced by 1 (what 0 always meant), when its variance is non-finite, or `<= 0`, or `<=
/// MISSING_BAND_REL x` the median of the positive finite band variances; with none of those every
/// band is missing.  The same rule and arithmetic as `SSDFitness.effective_variance` (DDFacet#182).
pub fn effective_pix_var(pix_var: &[f64], out: &mut Vec<f64>) {
    out.clear();
    out.extend(pix_var.iter().copied().filter(|v| v.is_finite() && *v > 0.0));
    out.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    let n = out.len();
    // numpy's median: the middle one, or the mean of the two middle ones
    let thr = if n == 0 {
        f64::NAN
    } else if n % 2 == 1 {
        MISSING_BAND_REL * out[n / 2]
    } else {
        MISSING_BAND_REL * ((out[n / 2 - 1] + out[n / 2]) / 2.0)
    };
    out.clear();
    out.extend(pix_var.iter().map(|&v| if v.is_finite() && v > 0.0 && v > thr { v } else { 1.0 }));
}

/// The fitness (maximised) of one individual.  `r = dirty - CM @ model`.
///
/// SSD3: `-sum_b sqrt(sum_p r^2 / v_b) - sum_b sqrt(sum_p min(r,0)^2 / v_b) / max(1, #{p: r_bp <
/// 0})`, `v_b` the pixel variance of band `b` (missing, see `effective_pix_var`, treated as 1); either term is dropped when its
/// cost function is off.
///
/// SSD2: `-[Chi2] sum_{b,p} r^2 / v - 100 sum_{p: Poly0_p < 0} Poly0_p^2 / v`, `v` the scalar
/// variance (no substitution: 0 gives `-inf`, a scalar has no band to be missing).  The second term is always on (`WeightMaxFunc["MinFlux"] =
/// 100` is set after the cost-function list) and reads the individual's `Poly0`, not the
/// residual.
///
/// `FitnessForm::Unified`, the same for both variants (DDFacet#63), with `v_b` as for SSD3, `N` =
/// `ndata` and `W` = `min_flux_weight`:
/// `-[Chi2] sum_b sqrt(sum_p r^2 / v_b) - [MinFlux] W sqrt(N) sum_b sqrt(sum_{r<0} r^2 / v_b /
/// max(1, #{p: r_bp < 0}))`.  The `MinFlux` term is the RMS of the negative residual in sigma
/// units times `sqrt(N)`: the scale of the `Chi2` term (`sqrt(N)` times the RMS of the residual),
/// so `W = 1` weighs a noise-like residual equally in both.  SSD2's always-on `Poly0` positivity
/// term is gone.
///
/// NaN comes back as `-inf`.
pub fn fitness(p: &GaProblem, indiv: &[f64], s: &mut FitScratch) -> f64 {
    for (d, &v) in s.v32.iter_mut().zip(indiv) {
        *d = v as f32;
    }
    build_poly_model_array(&p.plan(&s.v32), &mut s.model)
        .expect("GaProblem::new validated the spectral plan");
    let mut chi2 = 0.0f64;
    let mut min_flux = 0.0f64;
    let mut sum_sq_all = 0.0f64;
    if p.variant == Variant::Ssd3 || p.form == FitnessForm::Unified {
        effective_pix_var(p.pix_var, &mut s.var);
    }
    for b in 0..p.nband {
        let model = &s.model[b * p.nparm..(b + 1) * p.nparm];
        s.nz.clear();
        s.nz.extend(model.iter().enumerate().filter(|(_, &m)| m != 0.0).map(|(j, _)| j));
        let dense = 2 * s.nz.len() > p.nparm;
        let (mut sum_sq, mut neg_sq, mut n_neg) = (0.0f64, 0.0f64, 0usize);
        for d in 0..p.ndata {
            let row = &p.cm[(b * p.ndata + d) * p.nparm..(b * p.ndata + d + 1) * p.nparm];
            let mut conv = 0.0f64;
            if dense {
                for (&c, &m) in row.iter().zip(model) {
                    conv += c as f64 * m as f64;
                }
            } else {
                for &j in &s.nz {
                    conv += row[j] as f64 * model[j] as f64;
                }
            }
            let r = p.dirty[b * p.ndata + d] as f64 - conv;
            sum_sq += r * r;
            if r < 0.0 {
                neg_sq += r * r;
                n_neg += 1;
            }
        }
        match (p.form, p.variant) {
            (FitnessForm::Unified, _) => {
                let v = s.var[b];
                chi2 += (sum_sq / v).sqrt();
                min_flux += (neg_sq / v / n_neg.max(1) as f64).sqrt();
            }
            (FitnessForm::Upstream, Variant::Ssd3) => {
                let v = s.var[b];
                chi2 += (sum_sq / v).sqrt();
                min_flux += (neg_sq / v).sqrt() / n_neg.max(1) as f64;
            }
            (FitnessForm::Upstream, Variant::Ssd2) => sum_sq_all += sum_sq,
        }
    }
    let mut fit = 0.0;
    match (p.form, p.variant) {
        (FitnessForm::Unified, _) => {
            if p.cost_chi2 {
                fit -= chi2;
            }
            if p.cost_min_flux {
                fit -= p.min_flux_weight * (p.ndata as f64).sqrt() * min_flux;
            }
        }
        (FitnessForm::Upstream, Variant::Ssd3) => {
            if p.cost_chi2 {
                fit -= chi2;
            }
            if p.cost_min_flux {
                fit -= min_flux;
            }
        }
        (FitnessForm::Upstream, Variant::Ssd2) => {
            let v = p.pix_var[0];
            if p.cost_chi2 {
                fit -= sum_sq_all / v;
            }
            let neg_flux: f64 = indiv[..p.nparm].iter().filter(|&&x| x < 0.0).map(|&x| x * x).sum();
            fit -= SSD2_MIN_FLUX_WEIGHT * neg_flux / v;
        }
    }
    if fit.is_nan() {
        f64::NEG_INFINITY
    } else {
        fit
    }
}

// ---------------------------------------------------------------------------------------------
// Mutation
// ---------------------------------------------------------------------------------------------

/// `MovePix`: move `flux` of `Poly0` from `pix` to its neighbour `in_reg` (0..8) on the square
/// grid.  Does nothing when `flux == 0` or the neighbour is outside the square.  When the
/// neighbour cell is inside the square but not an island pixel the flux is **lost** (the source
/// is still decremented).  With `norder > 1` the destination's `Poly1` becomes the log2 of the
/// flux-weighted mean of `2^alpha` (destination flux weights the destination alpha, moved flux the
/// source alpha); an empty destination inherits the source alpha.  For mixed-sign fluxes the mean
/// is only used if it stays within `(1e-3, 1e3)` (false for NaN and inf).  `Poly >= 2` is
/// untouched.  Arithmetic in `f64`, the dtype of the Python individuals.
pub fn move_pix(p: &GaProblem, indiv: &mut [f64], pix: usize, flux: f64, in_reg: usize) {
    if flux == 0.0 {
        return;
    }
    let (i0, j0) = p.grid.cell_of_pix[pix];
    let (i1, j1) = (i0 + DX[in_reg], j0 + DY[in_reg]);
    if !p.grid.contains(i1, j1) {
        return;
    }
    let n = p.nparm;
    let dest = p.grid.pixel_at(i1, j1);
    let f0 = dest.map_or(0.0f64, |d| indiv[d]);
    let f2 = f0 + flux;
    if let Some(d) = dest {
        indiv[d] = f2;
    }
    indiv[pix] -= flux;
    if p.norder > 1 {
        if let Some(d) = dest {
            let a_src = indiv[n + pix];
            let a_dst = indiv[n + d];
            if f0 == 0.0 || !a_dst.is_finite() {
                // empty destination: it inherits the source alpha
                indiv[n + d] = a_src;
            } else if f0 > 0.0 && flux > 0.0 {
                // log2(f0 2^a_dst + flux 2^a_src) - log2(f2), shifted by the max alpha so 2^a
                // cannot overflow
                let m = a_dst.max(a_src);
                let s = (f0 * (a_dst - m).exp2() + flux * (a_src - m).exp2()) / f2;
                indiv[n + d] = m + s.log2();
            } else {
                // mixed-sign fluxes: the weighted mean is ill-defined, keep the range guard
                let v = (f0 / f2) * a_dst.exp2() + (flux / f2) * a_src.exp2();
                if 1e-3 < v && v < 1e3 {
                    indiv[n + d] = v.ln() / std::f64::consts::LN_2;
                }
            }
        }
    }
}

/// `sorted(set(int(rand * nnz)))`, mapped through `nz` to pixel indices.
pub fn pick_pixels(nz: &[usize], n_draws: usize, rng: &mut GaRng) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..n_draws).map(|_| rng.below(nz.len())).collect();
    idx.sort_unstable();
    idx.dedup();
    idx.into_iter().map(|i| nz[i]).collect()
}

/// `int(random.uniform(1, nmax))`.
pub fn draw_count(nmax: usize, rng: &mut GaRng) -> usize {
    (1.0 + (nmax as f64 - 1.0) * rng.uniform()) as usize
}

/// Mutate with a given type (0 flux, 1 zero, 2 move, 3 scale, 4 offset); the part of
/// `mutGaussian` after the type draw.  `nz` is the nonzero-`Poly0` set computed at the start.
pub fn mutate_typed(p: &GaProblem, indiv: &mut [f64], nz: &[usize], ty: usize, rng: &mut GaRng) {
    let n = p.nparm;
    let nnz = nz.len();
    if nnz == 0 {
        return;
    }
    match ty {
        0 => {
            for pix in pick_pixels(nz, draw_count(10, rng), rng) {
                for k in 0..p.nparam {
                    let g = rng.normal();
                    let cell = &mut indiv[k * n + pix];
                    let ds = if k == 0 {
                        // 0.1 * |DirtyArrayParmsMean - Poly0|, the value before this update
                        0.1 * (p.dirty_parms_mean[pix] as f64 - *cell).abs()
                    } else {
                        0.1
                    };
                    *cell += g * ds;
                }
            }
        }
        1 => {
            for pix in pick_pixels(nz, (nnz / 10).max(1), rng) {
                for k in 0..p.nparam {
                    indiv[k * n + pix] = 0.0;
                }
            }
        }
        2 => {
            let nmax = (n / 10).clamp(3, 10);
            for pix in pick_pixels(nz, draw_count(nmax, rng), rng) {
                let s = indiv[pix];
                let flux = s.min(rng.uniform() * s);
                let in_reg = (rng.uniform() * 8.0) as usize;
                move_pix(p, indiv, pix, flux, in_reg.min(7));
            }
        }
        3 => {
            let factor = 1.0 + rng.normal() * 0.01;
            for &pix in nz {
                indiv[pix] *= factor;
            }
        }
        _ => {
            let s_min = nz.iter().map(|&pix| indiv[pix].abs()).fold(f64::INFINITY, f64::min);
            let offset = rng.normal() * s_min;
            for &pix in nz {
                indiv[pix] += offset;
            }
        }
    }
}

/// `mutGaussian`: pick a type from the weights, then [`mutate_typed`].  With no nonzero `Poly0`
/// pixel nothing happens and nothing is drawn.
pub fn mutate(p: &GaProblem, indiv: &mut [f64], rng: &mut GaRng, cfg: &GaConfig) {
    let nz: Vec<usize> = (0..p.nparm).filter(|&j| indiv[j] != 0.0).collect();
    if nz.is_empty() {
        return;
    }
    let total: f64 = cfg.mut_weights.iter().sum();
    let r = rng.uniform();
    let mut cum = 0.0;
    let mut ty = 4;
    for (k, w) in cfg.mut_weights.iter().enumerate() {
        cum += w / total;
        if r < cum {
            ty = k;
            break;
        }
    }
    mutate_typed(p, indiv, &nz, ty, rng);
}

// ---------------------------------------------------------------------------------------------
// Crossover and selection
// ---------------------------------------------------------------------------------------------

/// deap `cxUniform`: each gene of the pair swaps with probability `indpb`.
pub fn cx_uniform(a: &mut [f64], b: &mut [f64], indpb: f64, rng: &mut GaRng) {
    for (x, y) in a.iter_mut().zip(b.iter_mut()) {
        if rng.uniform() < indpb {
            std::mem::swap(x, y);
        }
    }
}

/// The first maximum of `fits` among `aspirants` (deap's `max(key=fitness)`).
pub fn tournament_winner(fits: &[f64], aspirants: &[usize]) -> usize {
    let mut best = aspirants[0];
    for &a in &aspirants[1..] {
        if fits[a] > fits[best] {
            best = a;
        }
    }
    best
}

/// deap `selTournament`: `k` tournaments of `tournsize` aspirants drawn with replacement; the
/// winners' indices go to `out`.
pub fn sel_tournament(fits: &[f64], k: usize, tournsize: usize, rng: &mut GaRng, out: &mut Vec<usize>) {
    out.clear();
    let mut asp = vec![0usize; tournsize];
    for _ in 0..k {
        for a in asp.iter_mut() {
            *a = rng.below(fits.len());
        }
        out.push(tournament_winner(fits, &asp));
    }
}

/// deap `selBest(k=1)`: the first maximum.  `None` for an empty slice.
pub fn sel_best(fits: &[f64]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (i, &f) in fits.iter().enumerate() {
        if best.is_none_or(|b| f > fits[b]) {
            best = Some(i);
        }
    }
    best
}

// ---------------------------------------------------------------------------------------------
// Initial population
// ---------------------------------------------------------------------------------------------

/// `ReinitPop` noise applied in place to an individual already holding its model: `Poly0 +=
/// randn * 0.1 * max|M0| * |M0| / max|M0|` (zero pixels stay zero), `Poly >= 1 += randn * 0.1`.
/// The normals are drawn for every pixel, as numpy's `randn(size)` does.
pub fn put_noise(p: &GaProblem, indiv: &mut [f64], rng: &mut GaRng) {
    let n = p.nparm;
    let max0 = indiv[..n].iter().fold(0.0f64, |m, &v| m.max(v.abs()));
    let sig = 0.1 * max0;
    for v in indiv[..n].iter_mut() {
        let s = if max0 > 0.0 { v.abs() / max0 } else { v.abs() };
        *v += rng.normal() * sig * s;
    }
    for v in indiv[n..].iter_mut() {
        *v += rng.normal() * 0.1;
    }
}

/// `dst = src as f64`.
pub fn copy_f32(dst: &mut [f64], src: &[f32]) {
    for (d, &v) in dst.iter_mut().zip(src) {
        *d = v as f64;
    }
}

/// `GivePolyArrayMP_LinComb`: `sum_k w_k M_k`, `w = rand(K) / sum`.
pub fn lin_comb(models: &[f32], len: usize, out: &mut [f64], rng: &mut GaRng) {
    let k = models.len() / len;
    let mut w: Vec<f64> = (0..k).map(|_| rng.uniform()).collect();
    let total: f64 = w.iter().sum();
    w.iter_mut().for_each(|x| *x /= total);
    for (j, o) in out.iter_mut().enumerate() {
        let mut acc = 0.0f64;
        for (m, &wk) in w.iter().enumerate() {
            acc += wk * models[m * len + j] as f64;
        }
        *o = acc;
    }
}

/// The initial population, `nindiv * indiv_len` `f32`.
///
/// * No previous best (`None` or all zero): the first `P` individuals are the pure models; every
///   other one is a random linear combination.
/// * With one: the first `nindiv/10/2` individuals are the best with noise (individual 0 the
///   exact best), the rest as above (the pure models taking the first `P` of *those*).
///
/// Noise (`ReinitPop`): SSD3 leaves the pure models unchanged and noises a linear combination
/// with probability 0.5.  SSD2 noises everything but the first individual of each of its two
/// `ReinitPop` calls: the best-derived group's first (the exact best anyway) and the first of
/// the models group (pure model 0, or the first linear combination when there are no pure
/// models).
pub fn init_population(
    p: &GaProblem,
    init: &GaInit,
    nindiv: usize,
    rng: &mut GaRng,
) -> Result<Vec<f64>, String> {
    let len = p.indiv_len();
    let nlin = init.lincomb.len() / len;
    let npure = init.pure.len() / len;
    if nlin == 0 || !init.lincomb.len().is_multiple_of(len) {
        return Err(format!(
            "lincomb has {} elements, not a positive multiple of nparam * nparm = {len}",
            init.lincomb.len()
        ));
    }
    if !init.pure.len().is_multiple_of(len) {
        return Err(format!("pure has {} elements, not a multiple of {len}", init.pure.len()));
    }
    let best = match init.best {
        Some(b) if b.len() != len => {
            return Err(format!("best_indiv has {} elements but nparam * nparm = {len}", b.len()))
        }
        Some(b) if b.iter().any(|&v| v != 0.0) => Some(b),
        _ => None,
    };
    let n_best = if best.is_some() { nindiv / 10 / 2 } else { 0 };
    if best.is_some() && n_best == 0 {
        return Err(format!(
            "nindiv = {nindiv} is too small with a previous best: need nindiv >= 20 \
             (the Python indexes pop1[0] of an empty list)"
        ));
    }
    if nindiv - n_best < npure {
        return Err(format!(
            "{npure} pure models do not fit in the {} individuals left for them",
            nindiv - n_best
        ));
    }
    let mut pop = vec![0.0f64; nindiv * len];
    for (i, ind) in pop.chunks_exact_mut(len).enumerate() {
        if let Some(b) = best.filter(|_| i < n_best) {
            copy_f32(ind, b);
            if p.variant == Variant::Ssd3 || i != 0 {
                put_noise(p, ind, rng);
            }
            continue;
        }
        let j = i - n_best;
        if j < npure {
            copy_f32(ind, &init.pure[j * len..(j + 1) * len]);
            if p.variant == Variant::Ssd2 && j != 0 {
                put_noise(p, ind, rng);
            }
            continue;
        }
        lin_comb(init.lincomb, len, ind, rng);
        let noisy = match p.variant {
            Variant::Ssd3 => rng.uniform() >= 0.5,
            Variant::Ssd2 => j != 0,
        };
        if noisy {
            put_noise(p, ind, rng);
        }
    }
    if let Some(b) = best {
        copy_f32(&mut pop[..len], b);
    }
    Ok(pop)
}

// ---------------------------------------------------------------------------------------------
// Evolution
// ---------------------------------------------------------------------------------------------

pub fn eval_all(p: &GaProblem, pop: &[f64], fits: &mut [f64], s: &mut FitScratch) {
    let len = p.indiv_len();
    for (ind, f) in pop.chunks_exact(len).zip(fits.iter_mut()) {
        *f = fitness(p, ind, s);
    }
}

/// [`evolve`] that also records the best fitness of the initial population and of each
/// generation into `trace` (`ngen + 1` values), for the elitism check.
pub fn evolve_traced(
    p: &GaProblem,
    init: &GaInit,
    cfg: &GaConfig,
    rng: &mut GaRng,
    mut trace: Option<&mut Vec<f64>>,
) -> Result<(Vec<f64>, f64), String> {
    let len = p.indiv_len();
    let n = cfg.nindiv;
    if n == 0 {
        return Err("nindiv must be positive".to_string());
    }
    if cfg.mut_weights.iter().any(|w| w.is_nan() || *w < 0.0) || cfg.mut_weights.iter().sum::<f64>() <= 0.0 {
        return Err("mut_weights must be non-negative with a positive sum".to_string());
    }
    if !init.final_candidates.len().is_multiple_of(len) {
        return Err(format!(
            "final_candidates has {} elements, not a multiple of {len}",
            init.final_candidates.len()
        ));
    }
    let mut scratch = FitScratch::new(p);
    let mut pop = init_population(p, init, n, rng)?;
    let mut off = vec![0.0f64; n * len];
    let mut fits = vec![0.0f64; n];
    let mut off_fits = vec![0.0f64; n];
    let mut picks: Vec<usize> = Vec::with_capacity(n);
    eval_all(p, &pop, &mut fits, &mut scratch);
    let mut ib = sel_best(&fits).expect("nindiv > 0");
    let mut best: Vec<f64> = pop[ib * len..(ib + 1) * len].to_vec();
    if let Some(t) = trace.as_deref_mut() {
        t.push(fits[ib]);
    }

    for _gen in 1..=cfg.ngen {
        // select (tournament of 3, with replacement) and clone
        sel_tournament(&fits, n, 3, rng, &mut picks);
        for (o, &s) in picks.iter().enumerate() {
            off[o * len..(o + 1) * len].copy_from_slice(&pop[s * len..(s + 1) * len]);
        }
        // varAnd: crossover on adjacent pairs, then mutation
        for i in (1..n).step_by(2) {
            if rng.uniform() < cfg.cxpb {
                let (lo, hi) = off.split_at_mut(i * len);
                cx_uniform(&mut lo[(i - 1) * len..], &mut hi[..len], 0.5, rng);
            }
        }
        for o in 0..n {
            if rng.uniform() < cfg.mutpb {
                mutate(p, &mut off[o * len..(o + 1) * len], rng, cfg);
            }
        }
        // elitism
        off[..len].copy_from_slice(&best);
        eval_all(p, &off, &mut off_fits, &mut scratch);
        std::mem::swap(&mut pop, &mut off);
        std::mem::swap(&mut fits, &mut off_fits);
        ib = sel_best(&fits).expect("nindiv > 0");
        best.copy_from_slice(&pop[ib * len..(ib + 1) * len]);
        if let Some(t) = trace.as_deref_mut() {
            t.push(fits[ib]);
        }
    }

    // selBest(final_candidates + final_population): the candidates come first
    let ncand = init.final_candidates.len() / len;
    let cands: Vec<f64> = init.final_candidates.iter().map(|&v| v as f64).collect();
    let mut cand_fits = vec![0.0f64; ncand];
    eval_all(p, &cands, &mut cand_fits, &mut scratch);
    cand_fits.extend_from_slice(&fits);
    let ib = sel_best(&cand_fits).expect("nindiv > 0");
    let result = if ib < ncand {
        cands[ib * len..(ib + 1) * len].to_vec()
    } else {
        let k = ib - ncand;
        pop[k * len..(k + 1) * len].to_vec()
    };
    Ok((result, cand_fits[ib]))
}

/// The whole per-island GA: initial population, `ngen` generations of `eaSimple`, then the final
/// selection.  Returns the best individual (flat, `nparam * nparm`) and its fitness.
pub fn evolve(
    p: &GaProblem,
    init: &GaInit,
    cfg: &GaConfig,
    rng: &mut GaRng,
) -> Result<(Vec<f64>, f64), String> {
    evolve_traced(p, init, cfg, rng, None)
}

/// The number of bands: SSD3's `pix_var` (and SSD2's under `Unified`) has one entry per band;
/// SSD2's `Upstream` is a single scalar, so the band count comes from `freq_offsets` (`nband + 1`
/// entries).
pub fn band_count(variant: Variant, form: FitnessForm, pix_var: &[f64], freq_offsets: &[i32]) -> usize {
    match (variant, form) {
        (Variant::Ssd2, FitnessForm::Upstream) => freq_offsets.len().saturating_sub(1),
        _ => pix_var.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Owned arrays for a small island, borrowed into a [`GaProblem`].
    pub struct Owned {
        cm: Vec<f32>,
        dirty: Vec<f32>,
        dpm: Vec<f32>,
        pix_var: Vec<f64>,
        freqs: Vec<f64>,
        offsets: Vec<i32>,
        beam: Vec<f64>,
        wsq: Vec<f64>,
        jones: Vec<f64>,
        xy: Vec<i32>,
        nband: usize,
        ndata: usize,
        nparm: usize,
        norder: usize,
    }

    impl Owned {
        fn problem(&self) -> GaProblem<'_> {
            self.problem_with(Variant::Ssd3, &self.pix_var, true)
        }

        /// The island as `variant` sees it: SSD2 takes one scalar `pix_var`.
        fn problem_with<'a>(&'a self, variant: Variant, pix_var: &'a [f64], chi2: bool) -> GaProblem<'a> {
            self.problem_form(variant, pix_var, chi2, true, FitnessForm::Upstream, 1.0)
        }

        /// The island with an explicit fitness form and `MinFlux` switch and weight.
        fn problem_form<'a>(
            &'a self,
            variant: Variant,
            pix_var: &'a [f64],
            chi2: bool,
            min_flux: bool,
            form: FitnessForm,
            min_flux_weight: f64,
        ) -> GaProblem<'a> {
            GaProblem::new(GaArrays {
                variant,
                cm: &self.cm,
                dirty: &self.dirty,
                dirty_parms_mean: &self.dpm,
                pix_var,
                freqs: &self.freqs,
                freq_offsets: &self.offsets,
                ref_freq: 1.15e9,
                beam: &self.beam,
                beam_weight_sq_sum: &self.wsq,
                mean_jones_band: &self.jones,
                pix_xy: &self.xy,
                nparam: self.norder,
                norder: self.norder,
                nparm: self.nparm,
                ndata: self.ndata,
                nband: self.nband,
                cost_chi2: chi2,
                cost_min_flux: min_flux,
                form,
                min_flux_weight,
            })
            .expect("valid test problem")
        }
    }

    /// Two channels per band, unit beam, weight sum 2, jones 1: a flat spectrum gives `flux =
    /// Poly0` exactly.
    #[allow(clippy::type_complexity)]
    pub fn spectral(nband: usize) -> (Vec<f64>, Vec<i32>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let freqs: Vec<f64> = (0..2 * nband).map(|i| 1.0e9 + 0.05e9 * i as f64).collect();
        let offsets: Vec<i32> = (0..=nband).map(|b| 2 * b as i32).collect();
        (freqs, offsets, vec![1.0; 2 * nband], vec![2.0; nband], vec![1.0; nband])
    }

    /// The hand-computable case: 1 band, 2 data pixels, 2 parms, `norder = 1`.
    pub fn tiny(dirty: [f32; 2], var: f64) -> Owned {
        let (freqs, offsets, beam, wsq, jones) = spectral(1);
        Owned {
            cm: vec![1.0, 0.0, 0.5, 1.0],
            dirty: dirty.to_vec(),
            dpm: vec![0.0; 2],
            pix_var: vec![var],
            freqs,
            offsets,
            beam,
            wsq,
            jones,
            xy: vec![0, 0, 1, 0],
            nband: 1,
            ndata: 2,
            nparm: 2,
            norder: 1,
        }
    }

    /// An L-shaped island in a 3x3 square, 2 bands, `norder = 2`.  Cells (0,1), (0,2), (1,1),
    /// (1,2) of the square are not island pixels.
    pub fn lshape() -> Owned {
        let xy = vec![0, 0, 1, 0, 2, 0, 2, 1, 2, 2];
        let nparm = 5;
        let (freqs, offsets, beam, wsq, jones) = spectral(2);
        let mut cm = vec![0.0f32; 2 * nparm * nparm];
        for b in 0..2 {
            for d in 0..nparm {
                for q in 0..nparm {
                    let dx = (xy[2 * d] - xy[2 * q]) as f32;
                    let dy = (xy[2 * d + 1] - xy[2 * q + 1]) as f32;
                    cm[(b * nparm + d) * nparm + q] =
                        (-0.5 * (dx * dx + dy * dy)).exp() * (1.0 + 0.05 * b as f32);
                }
            }
        }
        let mut o = Owned {
            cm,
            dirty: vec![0.0; 2 * nparm],
            dpm: vec![0.5, 1.0, 0.4, 0.7, 0.3],
            pix_var: vec![0.01, 0.02],
            freqs,
            offsets,
            beam,
            wsq,
            jones,
            xy,
            nband: 2,
            ndata: nparm,
            nparm,
            norder: 2,
        };
        // dirty = conv(true model) + a deterministic wobble
        let truth = [0.0, 3.0, 0.0, 2.0, 0.0, 0.0, -0.7, 0.0, -0.7, 0.0];
        let p = o.problem();
        let mut model = vec![0.0f32; 2 * nparm];
        let v32: Vec<f32> = truth.iter().map(|&x| x as f32).collect();
        build_poly_model_array(&p.plan(&v32), &mut model).unwrap();
        let mut dirty = vec![0.0f32; 2 * nparm];
        for b in 0..2 {
            for d in 0..nparm {
                let mut acc = 0.0f32;
                for q in 0..nparm {
                    acc += p.cm[(b * nparm + d) * nparm + q] * model[b * nparm + q];
                }
                dirty[b * nparm + d] = acc + 0.05 * ((b * nparm + d) as f32 * 1.7).sin();
            }
        }
        drop(p);
        o.dirty = dirty;
        o
    }

    pub fn init_arrays() -> (Vec<f32>, Vec<f32>) {
        // two models (norder=2, nparm=5): flux on pixel 1 resp. 3, alpha -0.7 there
        let a = [0.0f32, 2.5, 0.0, 0.0, 0.0, 0.0, -0.7, 0.0, 0.0, 0.0];
        let b = [0.0f32, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, -0.7, 0.0];
        let lin: Vec<f32> = a.iter().chain(b.iter()).copied().collect();
        (lin.clone(), lin)
    }

    #[test]
    pub fn fitness_matches_hand_computation() {
        // model [2, 0] -> conv [2, 1]; dirty [1, 3] -> r [-1, 2]; v = 4
        let o = tiny([1.0, 3.0], 4.0);
        let p = o.problem();
        let mut s = FitScratch::new(&p);
        let f = fitness(&p, &[2.0, 0.0], &mut s);
        let want = -(1.25f64).sqrt() - 0.5;
        assert!((f - want).abs() < 1e-12, "{f} vs {want}");
        // two negatives: dirty [0, 0] -> r [-2, -1]: -sqrt(5/4) - sqrt(5/4)/2
        let o = tiny([0.0, 0.0], 4.0);
        let p = o.problem();
        let f = fitness(&p, &[2.0, 0.0], &mut s);
        let want = -1.5 * (1.25f64).sqrt();
        assert!((f - want).abs() < 1e-12, "{f} vs {want}");
        // zero variance is treated as 1: r [-2, -1]
        let o = tiny([0.0, 0.0], 0.0);
        let p = o.problem();
        let f = fitness(&p, &[2.0, 0.0], &mut s);
        let want = -1.5 * 5.0f64.sqrt();
        assert!((f - want).abs() < 1e-12, "{f} vs {want}");
    }

    #[test]
    pub fn fitness_dense_and_sparse_paths_agree() {
        let o = lshape();
        let p = o.problem();
        let mut s = FitScratch::new(&p);
        let sparse = [0.0, 3.0, 0.0, 0.0, 0.0, 0.0, -0.7, 0.0, 0.0, 0.0];
        let dense = [1.0, 3.0, 0.5, 0.2, 0.1, -0.5, -0.7, -0.6, -0.7, -0.4];
        for v in [sparse, dense] {
            let f = fitness(&p, &v, &mut s);
            // reference: dense convolution of the f32 model plane
            let v32: Vec<f32> = v.iter().map(|&x| x as f32).collect();
            let mut m = vec![0.0f32; 2 * 5];
            build_poly_model_array(&p.plan(&v32), &mut m).unwrap();
            let mut want = 0.0f64;
            for b in 0..2 {
                let (mut sq, mut nq, mut nn) = (0.0, 0.0, 0usize);
                for d in 0..5 {
                    let mut c = 0.0f64;
                    for q in 0..5 {
                        c += p.cm[(b * 5 + d) * 5 + q] as f64 * m[b * 5 + q] as f64;
                    }
                    let r = p.dirty[b * 5 + d] as f64 - c;
                    sq += r * r;
                    if r < 0.0 {
                        nq += r * r;
                        nn += 1;
                    }
                }
                want -= (sq / p.pix_var[b]).sqrt() + (nq / p.pix_var[b]).sqrt() / nn.max(1) as f64;
            }
            assert!((f - want).abs() <= 1e-12 * want.abs(), "{f} vs {want}");
        }
    }

    pub fn rng() -> GaRng {
        GaRng::from_key(&[42, 1, 2])
    }

    #[test]
    pub fn rng_is_deterministic_and_distributed() {
        let mut a = GaRng::from_key(&[1, 2, 3]);
        let mut b = GaRng::from_key(&[1, 2, 3]);
        let mut c = GaRng::from_key(&[1, 2, 4]);
        let (xa, xb, xc): (Vec<f64>, Vec<f64>, Vec<f64>) =
            ((0..8).map(|_| a.uniform()).collect(), (0..8).map(|_| b.uniform()).collect(), (0..8).map(|_| c.uniform()).collect());
        assert_eq!(xa, xb);
        assert_ne!(xa, xc);
        let mut r = rng();
        let n = 20000;
        let u: Vec<f64> = (0..n).map(|_| r.uniform()).collect();
        assert!(u.iter().all(|&x| (0.0..1.0).contains(&x)));
        let z: Vec<f64> = (0..n).map(|_| r.normal()).collect();
        let mean = z.iter().sum::<f64>() / n as f64;
        let var = z.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n as f64;
        assert!(mean.abs() < 0.03 && (var - 1.0).abs() < 0.05, "mean {mean} var {var}");
    }

    #[test]
    pub fn mutation_zero_clears_all_params_of_selected_pixels() {
        let o = lshape();
        let p = o.problem();
        let before = [1.0, 2.0, 3.0, 4.0, 5.0, -0.1, -0.2, -0.3, -0.4, -0.5];
        let nz: Vec<usize> = (0..5).collect();
        let mut r = rng();
        let mut v = before;
        mutate_typed(&p, &mut v, &nz, 1, &mut r);
        let zeroed: Vec<usize> = (0..5).filter(|&j| v[j] == 0.0).collect();
        assert_eq!(zeroed.len(), 1, "max(5/10, 1) = 1 draw");
        for j in 0..5 {
            if zeroed.contains(&j) {
                assert_eq!(v[5 + j], 0.0);
            } else {
                assert_eq!((v[j], v[5 + j]), (before[j], before[5 + j]));
            }
        }
    }

    #[test]
    pub fn mutation_scale_and_offset_touch_only_nonzero_poly0() {
        let o = lshape();
        let p = o.problem();
        let before = [0.0, 2.0, 0.0, -4.0, 8.0, 0.3, 0.3, 0.3, 0.3, 0.3];
        let nz = [1usize, 3, 4];
        // scale: a common factor on the nonzero pixels
        let mut v = before;
        mutate_typed(&p, &mut v, &nz, 3, &mut rng());
        let f = v[1] / before[1];
        assert!((f - 1.0).abs() < 0.1 && f != 1.0);
        for &j in &nz {
            assert!((v[j] - before[j] * f).abs() < 1e-12);
        }
        assert_eq!((v[0], v[2]), (0.0, 0.0));
        assert_eq!(v[5..], before[5..]);
        // offset: a common offset, scaled by the smallest |nonzero Poly0| (2.0)
        let mut v = before;
        mutate_typed(&p, &mut v, &nz, 4, &mut rng());
        let d = v[1] - before[1];
        assert!(d != 0.0);
        for &j in &nz {
            assert!((v[j] - before[j] - d).abs() < 1e-12);
        }
        assert_eq!((v[0], v[2]), (0.0, 0.0));
        assert_eq!(v[5..], before[5..]);
        let mut r = rng();
        assert!((d - r.normal() * 2.0).abs() < 1e-12, "offset = randn * min|nonzero Poly0|");
    }

    #[test]
    pub fn mutation_flux_changes_nonzero_pixels_only() {
        let o = lshape();
        let p = o.problem();
        let before = [0.0, 2.0, 0.0, 4.0, 0.0, 0.0, -0.5, 0.0, -0.5, 0.0];
        let nz = [1usize, 3];
        let mut v = before;
        mutate_typed(&p, &mut v, &nz, 0, &mut rng());
        assert!(v != before);
        for j in [0usize, 2, 4] {
            assert_eq!((v[j], v[5 + j]), (0.0, 0.0));
        }
    }

    #[test]
    pub fn move_pix_conserves_flux_between_island_pixels() {
        let o = lshape();
        let p = o.problem();
        // pixel 1 = (1,0); in_reg 6 = (+1, 0) -> (2,0) = pixel 2
        let mut v = [0.0, 3.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.25, 0.0, 0.0];
        move_pix(&p, &mut v, 1, 2.0, 6);
        assert_eq!((v[1], v[2]), (1.0, 3.0));
        assert!((v[..5].iter().sum::<f64>() - 4.0).abs() < 1e-12);
        // alpha: (f0/f2) 2^a_dst + (f1/f2) 2^a_src, a_src = source Poly1 (0.5), a_dst = dest
        // Poly1 (0.25), f0 = 1 (dest flux before), f1 = 2 (moved flux), f2 = 3
        let want = ((1.0 / 3.0) * 0.25f64.exp2() + (2.0 / 3.0) * 0.5f64.exp2()).log2();
        assert!((v[7] - want).abs() < 1e-12, "{} vs {want}", v[7]);
        assert_eq!(v[6], 0.5, "source Poly1 untouched");
    }

    #[test]
    pub fn move_pix_loses_flux_into_empty_square_cells_and_ignores_outside() {
        let o = lshape();
        let p = o.problem();
        // pixel 1 = (1,0); in_reg 4 = (0,+1) -> (1,1): inside the square, not an island pixel
        let mut v = [0.0, 3.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.25, 0.0, 0.0];
        move_pix(&p, &mut v, 1, 2.0, 4);
        assert_eq!(v[1], 1.0, "source decremented");
        assert_eq!(v[2], 1.0);
        assert!((v[..5].iter().sum::<f64>() - 2.0).abs() < 1e-12, "exactly Flux lost");
        assert_eq!(v[5..], [0.0, 0.5, 0.25, 0.0, 0.0], "Poly1 untouched");
        // in_reg 3 = (0,-1) -> (1,-1): outside the square -> nothing
        let mut w = [0.0, 3.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.25, 0.0, 0.0];
        let w0 = w;
        move_pix(&p, &mut w, 1, 2.0, 3);
        assert_eq!(w, w0);
        // zero flux: nothing
        move_pix(&p, &mut w, 1, 0.0, 6);
        assert_eq!(w, w0);
    }

    #[test]
    pub fn move_pix_alpha_update_has_a_range_and_nonfinite_guard() {
        let o = lshape();
        let p = o.problem();
        // mixed signs, mean = 2^30 * 1.5 - 0.5 >> 1e3: dest Poly1 unchanged
        let mut v = [0.0, 3.0, 1.0, 0.0, 0.0, 0.0, 30.0, 0.0, 0.0, 0.0];
        move_pix(&p, &mut v, 1, -0.5, 6);
        assert_eq!(v[7], 0.0);
        // f2 = 0 (negative source flux cancels the destination): a2 is inf/NaN, unchanged
        let mut v = [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.2, 0.3, 0.0, 0.0];
        move_pix(&p, &mut v, 1, -1.0, 6);
        assert_eq!(v[7], 0.3);
        assert_eq!(v[2], 0.0);
    }

    #[test]
    pub fn move_pix_alpha_empty_destination_inherits_and_large_alpha_does_not_overflow() {
        let o = lshape();
        let p = o.problem();
        // empty destination (pixel 2, stale Poly1 0.25): inherits the source Poly1
        let mut v = [0.0, 3.0, 0.0, 0.0, 0.0, 0.0, -0.7, 0.25, 0.0, 0.0];
        move_pix(&p, &mut v, 1, 1.0, 6);
        assert_eq!((v[1], v[2]), (2.0, 1.0));
        assert_eq!(v[7], -0.7);
        // both positive, alpha 2000: 2^2000 overflows f64, the shifted form does not
        let mut v = [0.0, 3.0, 1.0, 0.0, 0.0, 0.0, 2000.0, 1990.0, 0.0, 0.0];
        move_pix(&p, &mut v, 1, 1.0, 6);
        let want = 2000.0 + (0.5 + 0.5 * (-10.0f64).exp2()).log2();
        assert!((v[7] - want).abs() < 1e-9, "{} vs {want}", v[7]);
        // flux-paired: 1 Jy (a=-2) moved into 0.1 Jy (a=0) leans to the source alpha
        let mut v = [0.0, 1.0, 0.1, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0];
        move_pix(&p, &mut v, 1, 1.0, 6);
        assert!((v[7] - (-1.652)).abs() < 1e-3, "{}", v[7]);
    }

    #[test]
    pub fn mutate_without_nonzero_poly0_is_a_no_op() {
        let o = lshape();
        let p = o.problem();
        let mut v = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let v0 = v;
        let mut r = rng();
        mutate(&p, &mut v, &mut r, &GaConfig::new(1, 10));
        assert_eq!(v, v0);
        assert_eq!(r.uniform(), rng().uniform(), "nothing drawn");
    }

    #[test]
    pub fn cx_uniform_only_swaps_genes_between_the_pair() {
        let mut a: Vec<f64> = (0..200).map(|i| i as f64).collect();
        let mut b: Vec<f64> = (0..200).map(|i| 1000.0 + i as f64).collect();
        cx_uniform(&mut a, &mut b, 0.5, &mut rng());
        let mut swapped = 0;
        for i in 0..200 {
            let (x, y) = (a[i], b[i]);
            if x == i as f64 {
                assert_eq!(y, 1000.0 + i as f64);
            } else {
                assert_eq!((x, y), (1000.0 + i as f64, i as f64));
                swapped += 1;
            }
        }
        assert!((60..140).contains(&swapped), "about half swap, got {swapped}");
    }

    #[test]
    pub fn selection_picks_first_maximum() {
        let fits = [1.0, 5.0, 5.0, 2.0];
        assert_eq!(sel_best(&fits), Some(1));
        assert_eq!(sel_best(&[]), None);
        assert_eq!(tournament_winner(&fits, &[2, 1, 0]), 2);
        assert_eq!(tournament_winner(&fits, &[1, 2, 1]), 1);
        assert_eq!(tournament_winner(&fits, &[3, 0, 3]), 3);
        // tournaments never return an index out of range, and favour better ones
        let mut out = Vec::new();
        let f: Vec<f64> = (0..50).map(|i| i as f64).collect();
        sel_tournament(&f, 5000, 3, &mut rng(), &mut out);
        assert_eq!(out.len(), 5000);
        let mean = out.iter().sum::<usize>() as f64 / 5000.0;
        assert!(mean > 29.0, "tournament selection pressure, mean index {mean}");
    }

    #[test]
    pub fn init_population_layouts() {
        let o = lshape();
        let p = o.problem();
        let (lin, _) = init_arrays();
        let len = 10;
        // no best: the pure models first, unchanged
        let init = GaInit { lincomb: &lin, pure: &lin, final_candidates: &lin, best: None };
        let pop = init_population(&p, &init, 20, &mut rng()).unwrap();
        assert_eq!(pop.len(), 200);
        for (j, &v) in lin.iter().enumerate() {
            assert_eq!(pop[j], v as f64);
        }
        assert!(pop[2 * len..3 * len] != pop[3 * len..4 * len]);
        // an all-zero best means no best
        let zero = [0.0f32; 10];
        let init0 = GaInit { best: Some(&zero), ..init_clone(&init) };
        assert_eq!(init_population(&p, &init0, 20, &mut rng()).unwrap(), pop);
        // with a best: individual 0 is exactly it, individual 1 is it plus noise, then the
        // pure models, unchanged
        let best = [0.0f32, 1.0, 0.0, 1.5, 0.0, 0.0, -0.5, 0.0, -0.5, 0.0];
        let initb = GaInit { best: Some(&best), ..init_clone(&init) };
        let popb = init_population(&p, &initb, 50, &mut rng()).unwrap();
        for j in 0..len {
            assert_eq!(popb[j], best[j] as f64);
        }
        assert!(popb[len..2 * len] != popb[..len]);
        assert_eq!(popb[len] , 0.0, "zero pixels stay zero under noise");
        for (j, &v) in lin.iter().enumerate() {
            assert_eq!(popb[2 * len + j], v as f64, "pure models follow the n_best noisy ones");
        }
        // too few individuals for the best scheme
        assert!(init_population(&p, &initb, 10, &mut rng()).is_err());
    }

    pub fn init_clone<'a>(i: &GaInit<'a>) -> GaInit<'a> {
        GaInit { lincomb: i.lincomb, pure: i.pure, final_candidates: i.final_candidates, best: i.best }
    }

    #[test]
    pub fn evolve_is_deterministic_in_the_key_and_elitist() {
        let o = lshape();
        let p = o.problem();
        let (lin, _) = init_arrays();
        let init = GaInit { lincomb: &lin, pure: &lin, final_candidates: &lin, best: None };
        let cfg = GaConfig::new(60, 30);
        let mut t1 = Vec::new();
        let r1 = evolve_traced(&p, &init, &cfg, &mut GaRng::from_key(&[7, 1, 3]), Some(&mut t1)).unwrap();
        let r2 = evolve(&p, &init, &cfg, &mut GaRng::from_key(&[7, 1, 3])).unwrap();
        assert_eq!(r1.0, r2.0);
        assert_eq!(r1.1.to_bits(), r2.1.to_bits());
        let r3 = evolve(&p, &init, &cfg, &mut GaRng::from_key(&[7, 1, 4])).unwrap();
        assert_ne!(r1.0, r3.0, "a different key must give a different run");
        assert_eq!(t1.len(), 61);
        assert!(t1.windows(2).all(|w| w[1] >= w[0]), "elitism: best fitness never decreases");
        assert!(t1[60] > t1[0], "the GA improves on its initial population");
        // never worse than the best final candidate
        let mut s = FitScratch::new(&p);
        let cand_best = (0..2)
            .map(|k| {
                let c: Vec<f64> = lin[k * 10..(k + 1) * 10].iter().map(|&v| v as f64).collect();
                fitness(&p, &c, &mut s)
            })
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(r1.1 >= cand_best);
        // and the reported fitness is the individual's
        assert_eq!(fitness(&p, &r1.0, &mut s), r1.1);
    }

    #[test]
    pub fn final_selection_prefers_candidates_on_ties_and_wins_when_better() {
        let o = lshape();
        let p = o.problem();
        let (lin, _) = init_arrays();
        // zero generations, no mutation: the result is the best of candidates + population
        let good: Vec<f32> = vec![0.0, 3.0, 0.0, 2.0, 0.0, 0.0, -0.7, 0.0, -0.7, 0.0];
        let init = GaInit { lincomb: &lin, pure: &lin, final_candidates: &good, best: None };
        let (best, fit) = evolve(&p, &init, &GaConfig::new(0, 10), &mut rng()).unwrap();
        let g64: Vec<f64> = good.iter().map(|&v| v as f64).collect();
        assert_eq!(best, g64, "the truth beats the crude init population");
        let mut s = FitScratch::new(&p);
        assert_eq!(fit, fitness(&p, &g64, &mut s));
    }

    #[test]
    pub fn validation_errors_name_the_argument() {
        let mut o = tiny([1.0, 3.0], 4.0);
        o.cm.pop();
        let e = GaProblem::new(GaArrays {
            variant: Variant::Ssd3,
            cm: &o.cm,
            dirty: &o.dirty,
            dirty_parms_mean: &o.dpm,
            pix_var: &o.pix_var,
            freqs: &o.freqs,
            freq_offsets: &o.offsets,
            ref_freq: 1.0e9,
            beam: &o.beam,
            beam_weight_sq_sum: &o.wsq,
            mean_jones_band: &o.jones,
            pix_xy: &o.xy,
            nparam: 1,
            norder: 1,
            nparm: 2,
            ndata: 2,
            nband: 1,
            cost_chi2: true,
            cost_min_flux: true,
            form: FitnessForm::Upstream,
            min_flux_weight: 1.0,
        })
        .err()
        .expect("must fail");
        assert!(e.starts_with("cm has 3 elements"), "{e}");
    }

    #[test]
    pub fn unified_fitness_matches_hand_computation_for_both_variants() {
        for variant in [Variant::Ssd2, Variant::Ssd3] {
            let u = |o: &Owned, var: &[f64], chi2: bool, mf: bool, w: f64| {
                let p = o.problem_form(variant, var, chi2, mf, FitnessForm::Unified, w);
                fitness(&p, &[2.0, 0.0], &mut FitScratch::new(&p))
            };
            // model [2, 0] -> conv [2, 1]; dirty [1, 3] -> r [-1, 2]; v = 4; N = 2:
            // Chi2 = sqrt(5/4), MinFlux = sqrt(2) * sqrt(1/4 / 1)
            let o = tiny([1.0, 3.0], 4.0);
            let (c, m) = ((1.25f64).sqrt(), 2.0f64.sqrt() * 0.5);
            assert!((u(&o, &[4.0], true, true, 1.0) + c + m).abs() < 1e-12);
            // the weight scales MinFlux alone; each term alone
            assert!((u(&o, &[4.0], true, true, 2.0) + c + 2.0 * m).abs() < 1e-12);
            assert!((u(&o, &[4.0], true, false, 2.0) + c).abs() < 1e-12);
            assert!((u(&o, &[4.0], false, true, 2.0) + 2.0 * m).abs() < 1e-12);
            assert_eq!(u(&o, &[4.0], false, false, 2.0), 0.0);
            // two negatives: r [-2, -1]: MinFlux = sqrt(2) * sqrt(5/4 / 2)
            let o = tiny([0.0, 0.0], 4.0);
            let m = 2.0f64.sqrt() * (5.0f64 / 8.0).sqrt();
            assert!((u(&o, &[4.0], true, true, 1.0) + c + m).abs() < 1e-12);
            // no negative residual: r [1, 2], MinFlux is 0 (not 0/0)
            let o = tiny([3.0, 3.0], 4.0);
            assert!((u(&o, &[4.0], true, true, 1.0) + c).abs() < 1e-12);
            // zero variance is treated as 1: r [-2, -1]
            let o = tiny([0.0, 0.0], 0.0);
            let want = -5.0f64.sqrt() - 2.0f64.sqrt() * (2.5f64).sqrt();
            assert!((u(&o, &[0.0], true, true, 1.0) - want).abs() < 1e-12);
        }
    }

    #[test]
    pub fn unified_fitness_is_the_same_for_both_variants_and_has_no_poly0_term() {
        let o = lshape();
        let var = [0.02, 0.05];
        let [p2, p3] = [Variant::Ssd2, Variant::Ssd3]
            .map(|v| o.problem_form(v, &var, true, true, FitnessForm::Unified, 1.5));
        let dense = [1.0, 3.0, 0.5, 0.2, 0.1, -0.5, -0.7, -0.6, -0.7, -0.4];
        let neg_flux = [-1.0, 3.0, 0.5, -0.2, 0.1, -0.5, -0.7, -0.6, -0.7, -0.4];
        for v in [dense, neg_flux] {
            let f2 = fitness(&p2, &v, &mut FitScratch::new(&p2));
            let f3 = fitness(&p3, &v, &mut FitScratch::new(&p3));
            assert_eq!(f2, f3);
        }
        // reference, from the residual alone
        let v32: Vec<f32> = neg_flux.iter().map(|&x| x as f32).collect();
        let mut m = vec![0.0f32; 2 * 5];
        build_poly_model_array(&p2.plan(&v32), &mut m).unwrap();
        let mut want = 0.0f64;
        for b in 0..2 {
            let (mut sq, mut nq, mut nn) = (0.0, 0.0, 0usize);
            for d in 0..5 {
                let c: f64 = (0..5).map(|q| p2.cm[(b * 5 + d) * 5 + q] as f64 * m[b * 5 + q] as f64).sum();
                let r = p2.dirty[b * 5 + d] as f64 - c;
                sq += r * r;
                if r < 0.0 {
                    nq += r * r;
                    nn += 1;
                }
            }
            want -= (sq / var[b]).sqrt() + 1.5 * 5.0f64.sqrt() * (nq / var[b] / nn.max(1) as f64).sqrt();
        }
        let f = fitness(&p2, &neg_flux, &mut FitScratch::new(&p2));
        assert!((f - want).abs() <= 1e-12 * want.abs(), "{f} vs {want}");
    }

    #[test]
    pub fn unified_ssd2_wants_one_variance_per_band_and_upstream_one_scalar() {
        let o = lshape();
        let mk = |var: &[f64], form| {
            GaProblem::new(GaArrays {
                variant: Variant::Ssd2,
                cm: &o.cm,
                dirty: &o.dirty,
                dirty_parms_mean: &o.dpm,
                pix_var: var,
                freqs: &o.freqs,
                freq_offsets: &o.offsets,
                ref_freq: 1.15e9,
                beam: &o.beam,
                beam_weight_sq_sum: &o.wsq,
                mean_jones_band: &o.jones,
                pix_xy: &o.xy,
                nparam: o.norder,
                norder: o.norder,
                nparm: o.nparm,
                ndata: o.ndata,
                nband: o.nband,
                cost_chi2: true,
                cost_min_flux: true,
                form,
                min_flux_weight: 1.0,
            })
            .err()
        };
        assert!(mk(&[0.02, 0.05], FitnessForm::Unified).is_none());
        assert!(mk(&[0.02], FitnessForm::Upstream).is_none());
        assert!(mk(&[0.02], FitnessForm::Unified).unwrap().starts_with("pix_var has 1 elements"));
        assert!(mk(&[0.02, 0.05], FitnessForm::Upstream).unwrap().starts_with("pix_var has 2 elements"));
    }

    #[test]
    pub fn fitness_form_names_are_validated() {
        assert_eq!(FitnessForm::parse("upstream"), Ok(FitnessForm::Upstream));
        assert_eq!(FitnessForm::parse("unified"), Ok(FitnessForm::Unified));
        assert!(FitnessForm::parse("Unified").is_err());
    }

    #[test]
    pub fn variant_names_are_validated() {
        assert_eq!(Variant::parse("SSD2"), Ok(Variant::Ssd2));
        assert_eq!(Variant::parse("SSD3"), Ok(Variant::Ssd3));
        assert!(Variant::parse("ssd2").is_err());
    }

    #[test]
    pub fn ssd2_fitness_matches_hand_computation() {
        // model [2, 0] -> conv [2, 1]; dirty [1, 3] -> r [-1, 2]; v = 4: -(1 + 4) / 4, and no
        // negative Poly0 (the negative *residual* is not penalised: SSD2's MinFlux reads Poly0)
        let o = tiny([1.0, 3.0], 4.0);
        let var = [4.0];
        let p = o.problem_with(Variant::Ssd2, &var, true);
        let mut s = FitScratch::new(&p);
        let f = fitness(&p, &[2.0, 0.0], &mut s);
        assert!((f + 1.25).abs() < 1e-12, "{f}");
        // Poly0 = [2, -1]: conv [2, 0], r [-1, 3]: chi2 = 10/4; MinFlux = 100 * 1 / 4
        let f = fitness(&p, &[2.0, -1.0], &mut s);
        assert!((f + 27.5).abs() < 1e-12, "{f}");
        // Chi2 absent from SSDCostFunc: MinFlux is still there, with weight 100
        let p = o.problem_with(Variant::Ssd2, &var, false);
        let f = fitness(&p, &[2.0, -1.0], &mut s);
        assert!((f + 25.0).abs() < 1e-12, "{f}");
        // and with no negative flux either, nothing is left
        assert_eq!(fitness(&p, &[2.0, 0.5], &mut s), 0.0);
        // the variance is not substituted: 0 gives -inf (and 0/0, NaN, gives -inf too)
        let zero = [0.0];
        let p = o.problem_with(Variant::Ssd2, &zero, true);
        assert_eq!(fitness(&p, &[2.0, 0.0], &mut s), f64::NEG_INFINITY);
        let o0 = tiny([2.0, 1.0], 0.0);
        let p = o0.problem_with(Variant::Ssd2, &zero, true);
        assert_eq!(fitness(&p, &[2.0, 0.0], &mut s), f64::NEG_INFINITY);
    }

    pub fn eff(v: &[f64]) -> Vec<f64> {
        let mut out = Vec::new();
        effective_pix_var(v, &mut out);
        out
    }

    #[test]
    pub fn effective_pix_var_rule() {
        // DDFacet#182: missing = non-finite, <= 0, or <= 1e-6 x the median positive finite variance
        assert_eq!(eff(&[4e-11, 1e-30, 4e-11]), [4e-11, 1.0, 4e-11]);
        assert_eq!(eff(&[1e-11, 4e-11]), [1e-11, 4e-11]); // a realistic small variance stays
        assert_eq!(eff(&[0.0, 2.0, -1.0, f64::NAN, f64::INFINITY, 4.0]), [1.0, 2.0, 1.0, 1.0, 1.0, 4.0]);
        // the median of an even count is the mean of the two middle ones: 1e-6 * 2.5 = 2.5e-6
        assert_eq!(eff(&[2.4e-6, 2.0, 4.0, 3.0]), [1.0, 2.0, 4.0, 3.0]);
        assert_eq!(eff(&[2.6e-6, 2.0, 4.0, 3.0]), [2.6e-6, 2.0, 4.0, 3.0]);
        // nothing usable: every band missing, no NaN threshold leaks
        assert_eq!(eff(&[0.0, 0.0]), [1.0, 1.0]);
        assert_eq!(eff(&[f64::NAN, -1.0, f64::INFINITY]), [1.0, 1.0, 1.0]);
        assert_eq!(eff(&[]), Vec::<f64>::new());
    }

    #[test]
    pub fn a_tiny_band_variance_is_a_missing_band_not_a_blown_up_chi2() {
        let o = lshape();
        let mut s = FitScratch::new(&o.problem());
        let x = [0.0, 3.0, 0.0, 2.0, 0.0, 0.0, -0.7, 0.0, -0.7, 0.0];
        for variant in [Variant::Ssd3, Variant::Ssd2] {
            for (form, mf) in [(FitnessForm::Unified, 1.0), (FitnessForm::Upstream, 1.0)] {
                if variant == Variant::Ssd2 && form == FitnessForm::Upstream {
                    continue; // one scalar variance: no bands, see ssd2_fitness_matches_hand_computation
                }
                let mut fit = |v: &[f64]| {
                    let p = o.problem_form(variant, v, true, true, form, mf);
                    fitness(&p, &x, &mut s)
                };
                let missing = fit(&[0.01, 1.0]);
                for tiny in [1e-30, 0.0, f64::MIN_POSITIVE / 4.0, 1e-9 * 0.01] {
                    assert_eq!(fit(&[0.01, tiny]), missing, "{variant:?} {form:?} {tiny:e}");
                }
                // realistic: 1e-11 next to 4e-11 is kept, so it differs from "band 1 missing"
                let kept = fit(&[4e-11, 1e-11]);
                assert!(kept.is_finite() && kept != fit(&[4e-11, 1.0]), "{variant:?} {form:?}");
                // all bands tiny or zero: finite, equals every band missing
                let all = fit(&[1.0, 1.0]);
                assert!(all.is_finite());
                assert_eq!(fit(&[0.0, 0.0]), all);
                assert_eq!(fit(&[f64::NAN, -2.0]), all);
                // all positive and equally tiny: relative to their own median they are all kept
                assert!(fit(&[1e-30, 1e-30]).is_finite());
            }
        }
    }

    #[test]
    pub fn ssd2_fitness_sums_all_bands_without_normalisation() {
        let o = lshape();
        let var = [0.02];
        let p = o.problem_with(Variant::Ssd2, &var, true);
        let mut s = FitScratch::new(&p);
        let v = [1.0, 3.0, -0.5, 0.2, -0.1, -0.5, -0.7, -0.6, -0.7, -0.4];
        let f = fitness(&p, &v, &mut s);
        let v32: Vec<f32> = v.iter().map(|&x| x as f32).collect();
        let mut m = vec![0.0f32; 2 * 5];
        build_poly_model_array(&p.plan(&v32), &mut m).unwrap();
        let mut sq = 0.0f64;
        for b in 0..2 {
            for d in 0..5 {
                let mut c = 0.0f64;
                for q in 0..5 {
                    c += p.cm[(b * 5 + d) * 5 + q] as f64 * m[b * 5 + q] as f64;
                }
                let r = p.dirty[b * 5 + d] as f64 - c;
                sq += r * r;
            }
        }
        let want = -sq / 0.02 - 100.0 * (0.25 + 0.01) / 0.02;
        assert!((f - want).abs() <= 1e-12 * want.abs(), "{f} vs {want}");
    }

    #[test]
    pub fn ssd2_init_noise_layout() {
        let o = lshape();
        let var = [0.02];
        let p = o.problem_with(Variant::Ssd2, &var, true);
        let (lin, _) = init_arrays();
        let len = 10;
        // pixel 0 is zero in every model and Poly1 noise is drawn for every pixel, so a noisy
        // individual has a nonzero Poly1 there and a noise-free one has none
        let noisy = |ind: &[f64]| ind[5] != 0.0;
        // no best: only individual 0 (pure model 0) is noise-free; pure model 1 is noisy
        let init = GaInit { lincomb: &lin, pure: &lin, final_candidates: &[], best: None };
        let pop = init_population(&p, &init, 30, &mut rng()).unwrap();
        let ind = |i: usize| &pop[i * len..(i + 1) * len];
        assert!(ind(0).iter().zip(&lin).all(|(&a, &b)| a == b as f64));
        assert!(!noisy(ind(0)));
        assert!((1..30).all(|i| noisy(ind(i))), "every other individual is noisy");
        assert!(ind(1).iter().zip(&lin[len..]).any(|(&a, &b)| a != b as f64), "pure model 1 too");
        // no pure models: the first linear combination is the noise-free one
        let init = GaInit { pure: &[], ..init_clone(&init) };
        let pop = init_population(&p, &init, 30, &mut rng()).unwrap();
        let ind = |i: usize| &pop[i * len..(i + 1) * len];
        assert!(!noisy(ind(0)) && ind(0)[1] != 0.0);
        assert!((1..30).all(|i| noisy(ind(i))));
        // with a best (nindiv 50: 2 best-derived): 0 is the exact best, 1 is it plus noise,
        // 2 is pure model 0 and noise-free, everything after it is noisy
        let best = [0.0f32, 1.0, 0.0, 1.5, 0.0, 0.0, -0.5, 0.0, -0.5, 0.0];
        let init = GaInit { pure: &lin, best: Some(&best), ..init_clone(&init) };
        let pop = init_population(&p, &init, 50, &mut rng()).unwrap();
        let ind = |i: usize| &pop[i * len..(i + 1) * len];
        assert!(ind(0).iter().zip(&best).all(|(&a, &b)| a == b as f64));
        assert!(noisy(ind(1)));
        assert!(ind(2).iter().zip(&lin).all(|(&a, &b)| a == b as f64));
        assert!((3..50).all(|i| noisy(ind(i))));
        // SSD3, for contrast, leaves its pure models alone and noises a linear combination about
        // half the time
        let p3 = o.problem();
        let pop3 = init_population(&p3, &init, 50, &mut rng()).unwrap();
        let quiet = (4..50).filter(|&i| pop3[i * len + 5] == 0.0).count();
        assert!((10..36).contains(&quiet), "about half of 46, got {quiet}");
        assert!(pop3[2 * len..3 * len].iter().zip(&lin).all(|(&a, &b)| a == b as f64));
        assert!(pop3[3 * len..4 * len].iter().zip(&lin[len..]).all(|(&a, &b)| a == b as f64));
    }

    #[test]
    pub fn ssd2_evolve_is_deterministic_and_selects_from_the_population() {
        let o = lshape();
        let var = [0.02];
        let p = o.problem_with(Variant::Ssd2, &var, true);
        let (lin, _) = init_arrays();
        let init = GaInit { lincomb: &lin, pure: &lin, final_candidates: &[], best: None };
        let cfg = GaConfig::new(40, 30);
        let mut t = Vec::new();
        let r1 = evolve_traced(&p, &init, &cfg, &mut GaRng::from_key(&[7, 1, 3]), Some(&mut t)).unwrap();
        let r2 = evolve(&p, &init, &cfg, &mut GaRng::from_key(&[7, 1, 3])).unwrap();
        assert_eq!(r1.0, r2.0);
        assert!(t.windows(2).all(|w| w[1] >= w[0]), "elitism");
        assert_eq!(r1.1, t[40], "no candidates: the final best is the population's");
        assert_eq!(fitness(&p, &r1.0, &mut FitScratch::new(&p)), r1.1);
    }

    #[test]
    pub fn square_grid_matches_set_square_grid() {
        let g = SquareGrid::new(&[10, 5, 12, 5, 11, 9]).unwrap();
        // x span 3, y span 5 -> side 5 (odd already)
        assert_eq!(g.side, 5);
        assert_eq!(g.cell_of_pix, vec![(0, 0), (2, 0), (1, 4)]);
        let g = SquareGrid::new(&[0, 0, 3, 0]).unwrap();
        assert_eq!(g.side, 5, "x span 4 is made odd");
    }
}
