//! Slice 3 (#25 / #22 phase 1b) — which accumulation strategy can the batched
//! degridder use?  A measurement, not a guess.
//!
//! The degrid kernel is called **per facet** and every facet subtracts into the
//! **same** `vis` buffer (`degrid.rs:276-287`), so the sum over facets is the
//! thing any parallel scheme has to resolve.  Today that is safe because the
//! fan-out is separate *processes* and every row update holds a named POSIX
//! semaphore (`sem::RowLock`, `degrid.rs:249`).  Moving the fan-out to rayon
//! threads inside one process poses the question this module answers:
//! **do those row locks scale, or do they serialise?**
//!
//! Three candidate strategies, measured against each other and against a serial
//! baseline, at 1..N threads:
//!
//! * **A — locks.**  `par_iter` over facets, all sharing one `vis`, relying on
//!   the existing `sem::RowLock` per row.  This is what the multi-process path
//!   already does, so if it scales it is the cheapest possible change: the batch
//!   becomes plumbing around the kernel that exists.
//! * **B — private buffers + reduce.**  Each facet accumulates into its own
//!   zeroed buffer; the caller adds the buffers into `vis` afterwards.  No locks
//!   at all, at a cost of `n_facets x vis` memory.
//! * **C — disjoint rows.**  Each thread owns a disjoint range of rows and walks
//!   **all** facets for its own rows, via a row-filtered block map.  No locks and
//!   no extra buffers, because no two threads touch the same row.
//!
//! **Correctness is checked, not assumed.**  A benchmark that reports a time for
//! a wrong answer is worse than no benchmark: strategies A and C both alias one
//! `vis` buffer from several rayon tasks (which is precisely what the locks and
//! the disjointness are for), so each is compared against the serial result
//! before its timing is believed.  This is also the check that would catch a
//! lock protocol that lets two writers into one row.
//!
//! ## Why a Rust fixture rather than the pipeline
//!
//! The crate had no way to call the degridder without Python: the only
//! construction of `DegridArgs` in the tree was inside the `pyDeGridderWPol`
//! wrapper (`lib.rs:862`).  A question about lock contention and reduction
//! order is answerable here, in seconds, and answering it here is what keeps it
//! off the pipeline (see #22 phase 2).
//!
//! ## What this deliberately does not do
//!
//! It does not test BDA smearing, Jones, or the visibility weights: all are
//! `None`/disabled so that the measurement is the accumulation strategy and
//! nothing else.  The production parity gate is the C++ golden harness
//! (`Tests/GridderHarness/`), which this module cannot replace.

#![cfg(test)]

/// `sem::set_semaphores` installs **process-global** state, and cargo runs tests on
/// parallel threads, so any two tests that install a semaphore set will unlink each
/// other's semaphores mid-run.  The symptoms look like kernel bugs -- a failing
/// `degridder` complaining that no semaphores are installed, or a status vector with
/// failures in it -- which is exactly what happened when the first five tests that
/// touch the set were added alongside each other.  The guard is shared with the
/// other modules that install semaphores (`testutil::sem_guard`), because a lock
/// private to this file cannot serialise against theirs.
fn sem_guard() -> std::sync::MutexGuard<'static, ()> {
    crate::testutil::sem_guard()
}


// ## ⚠️ Read the speedups on this machine with the topology in mind
//
// The box this was developed on is an **Intel i5-8365U: 4 physical cores, 2 threads
// per core (SMT), 8 logical CPUs**, so every "8-thread" figure below and in
// `the_cap_is_bandwidth_or_serialisation` / `the_row_semaphore_set_size_caps_scaling`
// is **4 physical cores**.  The ~2.5x plateau those tests show is what 4 cores
// deliver for this workload, so it is **not** evidence of a software limit -- and the
// three hypotheses I tried to test with it (memory bandwidth, lock-set granularity,
// object sharing) could none of them have been the limiting factor at this size.
//
// Check `lscpu` **before** drawing a scaling conclusion: a reader who sees only
// "2.5x at 8 threads" will look for a software cause, and the release record already
// carried that plateau as "unexplained" until the topology was checked.


use crate::degrid::DegridArgs;
use crate::sem;
use crate::stokes::{CorrFormat, OutStokes};
use num_complex::Complex32;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// One rayon pool per size, built on first use and reused.
///
/// `batch.rs:37` caches its pool for exactly this reason.  The first version of
/// this experiment built a fresh pool inside every timed region, so the numbers
/// included pool construction and the curve read lower than the strategies
/// deserve -- a measurement flaw, caught by asking what else was inside the
/// timer.
fn pool(threads: usize) -> Arc<rayon::ThreadPool> {
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    let pools = POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = pools.lock().expect("pool cache");
    guard
        .entry(threads)
        .or_insert_with(|| {
            Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("pool"),
            )
        })
        .clone()
}

/// A synthetic but structurally faithful degrid problem.
struct Fixture {
    grid: Vec<Complex32>,
    n_grid_chan: usize,
    n_grid_pol: usize,
    n_grid_x: usize,
    n_grid_y: usize,
    vis0: Vec<Complex32>,
    n_rows: usize,
    n_chan: usize,
    n_corr: usize,
    uvw: Vec<f64>,
    freqs: Vec<f64>,
    chan_mapping: Vec<i32>,
    cfs: Vec<Vec<Complex32>>,
    cf_sides: Vec<usize>,
    mapping: Vec<i32>,
    /// facet centres: (l0, m0)
    facets: Vec<(f64, f64)>,
    overs: i64,
}

/// Block map for `n_rows` rows in blocks of `block_rows`, all channels.
///
/// Encoding copied from the decoder's own sample (`blockmap.rs:95-103`), because
/// getting this wrong makes every block silently `continue` and the benchmark
/// measure nothing.
fn build_mapping(n_rows: usize, n_chan: usize, block_rows: usize) -> Vec<i32> {
    let n_blocks = n_rows.div_ceil(block_rows);
    let mut buf: Vec<i32> = Vec::new();
    buf.push(n_blocks as i32);
    buf.push(0); // high word
    for b in 0..n_blocks {
        let first = b * block_rows;
        let last = ((b + 1) * block_rows).min(n_rows);
        buf.push((last - first) as i32 + 2); // +2 for chStart/chEnd
    }
    for b in 0..n_blocks {
        let first = b * block_rows;
        let last = ((b + 1) * block_rows).min(n_rows);
        buf.push(0); // chStart
        buf.push(n_chan as i32); // chEnd
        for r in first..last {
            buf.push(r as i32);
        }
    }
    buf
}

impl Fixture {
    pub fn new(n_rows: usize, n_chan: usize, n_facets: usize) -> Fixture {
        Fixture::with_support(n_rows, n_chan, n_facets, 8)
    }

    pub fn with_support(n_rows: usize, n_chan: usize, n_facets: usize, support: usize) -> Fixture {
        let (n_grid_x, n_grid_y) = (64usize, 64usize);
        let (n_grid_chan, n_grid_pol) = (2usize, 4usize);
        let n_corr = 4usize;
        let overs = 2i64;
        let n_conv = support * overs as usize; // 16, a multiple of overs

        let grid: Vec<Complex32> = (0..n_grid_chan * n_grid_pol * n_grid_x * n_grid_y)
            .map(|i| Complex32::new((i % 17) as f32 * 0.01, (i % 13) as f32 * 0.01))
            .collect();

        // padding so the CF patch read at cfoff is in range
        let cf_len = 8192;
        let cfs = vec![vec![Complex32::new(0.01, -0.005); cf_len]];

        let uvw: Vec<f64> = (0..n_rows * 3).map(|_| 0.0).collect();
        let freqs: Vec<f64> = (0..n_chan)
            .map(|c| 1.0e9 + 1.0e6 * c as f64)
            .collect();
        // every visibility channel maps into grid plane 0 or 1
        let chan_mapping: Vec<i32> = (0..n_chan).map(|c| (c % n_grid_chan) as i32).collect();

        let facets: Vec<(f64, f64)> = (0..n_facets)
            .map(|f| {
                let a = f as f64;
                (1.0e-3 * a, -7.0e-4 * a)
            })
            .collect();

        Fixture {
            grid,
            n_grid_chan,
            n_grid_pol,
            n_grid_x,
            n_grid_y,
            vis0: vec![Complex32::new(1.0, 0.5); n_rows * n_chan * n_corr],
            n_rows,
            n_chan,
            n_corr,
            uvw,
            freqs,
            chan_mapping,
            cfs,
            cf_sides: vec![n_conv],
            mapping: build_mapping(n_rows, n_chan, 100),
            facets,
            overs,
        }
    }

    pub fn vis_len(&self) -> usize {
        self.n_rows * self.n_chan * self.n_corr
    }

    /// Run one facet into `vis` under the given block map.
    ///
    /// `mapping` is a parameter so strategy C can hand each thread a row-filtered
    /// map: that restriction *is* the disjointness, and it is why C needs no
    /// locks and no reduction.
    pub fn run_facet(&self, vis: &mut [Complex32], mapping: &[i32], i_facet: usize) {
        let cf_refs: Vec<&[Complex32]> = self.cfs.iter().map(|c| c.as_slice()).collect();
        let (l0, m0) = self.facets[i_facet];
        let mut args = DegridArgs {
            // every block: these fixtures model a single call
            block_lo: 0,
            block_start: None,
            block_hi: usize::MAX,
            grid: &self.grid,
            basis: None,
            n_grid_chan: self.n_grid_chan,
            n_grid_pol: self.n_grid_pol,
            n_grid_x: self.n_grid_x,
            n_grid_y: self.n_grid_y,
            vis: crate::degrid::VisOut::new(vis),
            n_corr: self.n_corr,
            n_chan: self.n_chan,
            uvw: &self.uvw,
            n_rows: self.n_rows,
            cfs: &cf_refs,
            cfs_conj: &cf_refs,
            cf_sides: &self.cf_sides,
            cf_conj_sides: &self.cf_sides,
            wave_ref_wave: 1.0,
            wmax: 1.0,
            n_wplanes: 1.0,
            overs: self.overs,
            incr_u: 1.0e-6,
            incr_v: 1.0e-6,
            cu: 0.0,
            cv: 0.0,
            l0,
            m0,
            chan_equidistant: true,
            freqs: &self.freqs,
            mapping,
            chan_mapping: &self.chan_mapping,
            l_smearing: None,
            corr_format: CorrFormat::Linear4,
            out_stokes: OutStokes::IQUV,
            n_pol: 4,
        };
        crate::degrid_rows::degridder_rows(&mut args, None).expect("degridder");
    }
}

/// Serial baseline: every facet, one after another, into one buffer.
fn strategy_serial(fx: &Fixture, vis: &mut [Complex32]) {
    let mapping = fx.mapping.clone();
    for i in 0..fx.facets.len() {
        fx.run_facet(vis, &mapping, i);
    }
}

/// A — rayon over facets, one shared `vis`, the existing row locks.
///
/// The aliasing is explicit and unsafe because that is exactly what the locks
/// exist to make safe; in production this path goes through the Python entry
/// (as `batch.rs` does), where the borrow rules do not apply.
fn strategy_locks(fx: &Fixture, vis: &mut [Complex32], threads: usize) {
    let ptr = vis.as_mut_ptr() as usize;
    let len = vis.len();
    let pool = pool(threads);
    pool.install(|| {
        (0..fx.facets.len()).into_par_iter().for_each(|i| {
            let slice = unsafe { std::slice::from_raw_parts_mut(ptr as *mut Complex32, len) };
            fx.run_facet(slice, &fx.mapping, i);
        })
    });
}

/// B — each facet into its own zeroed buffer, then one reduce into `vis`.
///
/// Each buffer holds `0 - contribution`, so `vis + sum(buffers)` is the same sum
/// the serial path builds in place -- but **not** bit-identically: measured
/// `1.4e-7` relative, because `vis + b0 + b1 + ...` associates differently from
/// `((vis - c0) - c1) - ...`.  I wrote "bit-comparable" here before measuring it;
/// the measurement disagreed, which is the reason the test asserts a tolerance
/// rather than equality.
fn strategy_buffers(fx: &Fixture, vis: &mut [Complex32], threads: usize) {
    let pool = pool(threads);
    let buffers: Vec<Vec<Complex32>> = pool.install(|| {
        (0..fx.facets.len())
            .into_par_iter()
            .map(|i| {
                let mut buf = vec![Complex32::new(0.0, 0.0); fx.vis_len()];
                fx.run_facet(&mut buf, &fx.mapping, i);
                buf
            })
            .collect()
    });
    for buf in &buffers {
        for (dst, src) in vis.iter_mut().zip(buf.iter()) {
            *dst += *src;
        }
    }
}

/// Row-filtered block map: only rows in `[lo, hi)`.
fn mapping_for_rows(mapping: &[i32], lo: usize, hi: usize) -> Vec<i32> {
    // The production helper, since the batch now uses the same partition: one
    // implementation, so the priced arm and the landed one cannot drift apart.
    crate::blockmap::filter_rows(mapping, lo, hi).expect("parse")
}

/// C — disjoint row ranges; each thread walks all facets for its own rows.
///
/// No locks and no reduction: two threads never write the same row.  This is the
/// strategy the row semaphore protocol suggests, because the write is already
/// per-row and rows do not interact inside the kernel.
fn strategy_rows(fx: &Fixture, vis: &mut [Complex32], threads: usize) {
    let ptr = vis.as_mut_ptr() as usize;
    let len = vis.len();
    let n_rows = fx.n_rows;
    let chunk = n_rows.div_ceil(threads);
    let maps: Vec<Vec<i32>> = (0..threads)
        .map(|t| {
            let lo = t * chunk;
            let hi = ((t + 1) * chunk).min(n_rows);
            mapping_for_rows(&fx.mapping, lo, hi)
        })
        .collect();
    let pool = pool(threads);
    pool.install(|| {
        maps.into_par_iter().for_each(|map| {
            let slice = unsafe { std::slice::from_raw_parts_mut(ptr as *mut Complex32, len) };
            for i in 0..fx.facets.len() {
                fx.run_facet(slice, &map, i);
            }
        })
    });
}

fn max_rel_diff(a: &[Complex32], b: &[Complex32]) -> f64 {
    let mut worst = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let d = ((x.re - y.re).powi(2) + (x.im - y.im).powi(2)).sqrt() as f64;
        let m = (x.re.hypot(x.im)).max(y.re.hypot(y.im)).max(1e-30) as f64;
        worst = worst.max(d / m);
    }
    worst
}

fn sem_names() -> Vec<String> {
    sem_names_n(64)
}

/// `irow % n` maps rows onto lock objects (`sem.rs:101`), so `n` sets how often two
/// rows that are logically independent share one lock.  Small `n` means false
/// contention between rows that have nothing to do with each other.
fn sem_names_n(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("/ddf_scaling_{}_{}", std::process::id(), i)).collect()
}

#[test]
fn the_degrid_accumulation_strategies_are_consistent_then_measured() {
    let _serial = sem_guard();
    sem::set_semaphores(sem_names()).expect("semaphores");

    // Sized so the kernel does real work: if every block silently `continue`s
    // (CF patch out of range, grid position outside the grid) the timings below
    // would be meaningless -- so the work is asserted, not assumed.
    let fx = Fixture::new(20_000, 32, 16);
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);

    let mut serial = fx.vis0.clone();
    let t = Instant::now();
    strategy_serial(&fx, &mut serial);
    let t_serial = t.elapsed();

    // If the kernel did nothing, `serial` would still equal `vis0` elementwise.
    let moved = serial
        .iter()
        .zip(fx.vis0.iter())
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        moved > serial.len() / 2,
        "the fixture did not exercise the kernel: only {} of {} visibilities changed, \
         so every timing below would be measuring nothing",
        moved,
        serial.len()
    );

    let mut locks = fx.vis0.clone();
    strategy_locks(&fx, &mut locks, threads);
    let d_locks = max_rel_diff(&serial, &locks);

    let mut buffers = fx.vis0.clone();
    strategy_buffers(&fx, &mut buffers, threads);
    let d_buffers = max_rel_diff(&serial, &buffers);

    let mut rows = fx.vis0.clone();
    strategy_rows(&fx, &mut rows, threads);
    let d_rows = max_rel_diff(&serial, &rows);

    println!("\n--- degrid accumulation strategies ({} threads) ---", threads);
    println!("fixture: {} rows, {} chan, {} corr, {} facets, {} blocks",
             fx.n_rows, fx.n_chan, fx.n_corr, fx.facets.len(),
             crate::blockmap::BlockMap::parse(&fx.mapping).unwrap().n_blocks());
    println!("serial           {:>9.4}s", t_serial.as_secs_f64());
    println!("A locks          worst rel diff vs serial = {:.3e}", d_locks);
    println!("B buffers+reduce worst rel diff vs serial = {:.3e}", d_buffers);
    println!("C disjoint rows  worst rel diff vs serial = {:.3e}", d_rows);

    // Correctness first: a fast wrong answer is not a candidate.
    assert!(d_locks < 1e-5, "strategy A (locks) disagrees with serial: {:.3e}", d_locks);
    assert!(d_buffers < 1e-5, "strategy B disagrees with serial: {:.3e}", d_buffers);
    assert!(d_rows < 1e-5, "strategy C disagrees with serial: {:.3e}", d_rows);

    println!("\n--- scaling curve (speedup vs serial, 1..{} threads) ---", threads);
    println!("{:>8} {:>12} {:>12} {:>12}", "threads", "A locks", "B buffers", "C rows");
    let mut curve = Vec::new();
    for n in 1..=threads {
        let mut v = fx.vis0.clone();
        let t = Instant::now();
        strategy_locks(&fx, &mut v, n);
        let a = t.elapsed().as_secs_f64() / t_serial.as_secs_f64();

        let mut v = fx.vis0.clone();
        let t = Instant::now();
        strategy_buffers(&fx, &mut v, n);
        let b = t.elapsed().as_secs_f64() / t_serial.as_secs_f64();

        let mut v = fx.vis0.clone();
        let t = Instant::now();
        strategy_rows(&fx, &mut v, n);
        let c = t.elapsed().as_secs_f64() / t_serial.as_secs_f64();

        println!("{:>8} {:>11.2}x {:>11.2}x {:>11.2}x", n, 1.0 / a, 1.0 / b, 1.0 / c);
        curve.push((n, 1.0 / a, 1.0 / b, 1.0 / c));
    }

    // The point of the exercise: at more than one thread, at least one strategy
    // must actually use the cores.  If none does, the batch cannot be built on
    // any of them and the design question is unanswered rather than answered.
    let best = curve
        .iter()
        .filter(|(n, ..)| *n > 1)
        .map(|(_, a, b, c)| a.max(*b).max(*c))
        .fold(0.0f64, f64::max);
    println!("\nbest speedup above 1 thread: {:.2}x", best);
    assert!(
        best > 1.3,
        "no strategy exceeded 1.3x at any thread count (best {:.2}x): the row locks, \
         the buffers and the row partition all fail to scale, so phase 1b needs a \
         different decomposition rather than one of these three",
        best
    );

    sem::delete_semaphores();
}

#[test]
fn the_cap_is_bandwidth_or_serialisation() {
    let _serial = sem_guard();
    // Strategy C takes no locks at all, so whatever caps *it* cannot be the row
    // semaphores.  Support (the CF side, hence the flops per grid cell read) is the
    // lever: more maths per byte read should improve scaling if the limit is memory
    // bandwidth, and should not if the limit is serialisation or granularity.
    sem::set_semaphores(sem_names()).expect("semaphores");
    let threads = 8usize;
    println!("\n--- does scaling improve with compute intensity? (strategy C, {} threads) ---", threads);
    println!("{:>8} {:>10} {:>12} {:>10}", "support", "serial s", "8-thread s", "speedup");
    let mut curve = Vec::new();
    for support in [4usize, 8, 16, 32] {
        // Sized so the serial run is ~1 s: at 0.018 s the 8-thread run finished in
        // 6 ms and thread start-up dominated -- the first version of this sweep
        // produced a 0.88x 'spread' that was pure noise.  Facets add work without
        // adding memory (they re-read one grid).
        let fx = Fixture::with_support(20_000, 32, 64, support);
        let mut v = fx.vis0.clone();
        let t = Instant::now();
        strategy_serial(&fx, &mut v);
        let serial = t.elapsed().as_secs_f64();

        let mut v = fx.vis0.clone();
        let t = Instant::now();
        strategy_rows(&fx, &mut v, threads);
        let par = t.elapsed().as_secs_f64();

        println!("{:>8} {:>10.4} {:>12.4} {:>9.2}x", support, serial, par, serial / par);
        curve.push((support, serial / par));
    }
    let spread = curve.iter().map(|c| c.1).fold(0.0f64, f64::max)
        - curve.iter().map(|c| c.1).fold(f64::MAX, f64::min);
    println!("spread across support: {:.2}x", spread);
    sem::delete_semaphores();
}

#[test]
fn the_row_semaphore_set_size_caps_scaling() {
    let _serial = sem_guard();
    // Strategy C gives each thread a disjoint range of rows, so two threads never
    // *want* the same row -- but the kernel still takes `RowLock` per row, and
    // `irow % n_semaphores` means disjoint rows share a lock object whenever
    // `n_semaphores` is small.  If scaling rises with the lock-set size, the row
    // semaphores are the cap and the thread path does not need them at all.
    let threads = 8usize;
    println!("\n--- does the lock-set size cap scaling? (strategy C, {} threads) ---", threads);
    println!("{:>10} {:>10} {:>12} {:>10}", "semaphores", "serial s", "8-thread s", "speedup");
    let mut curve = Vec::new();
    for n in [64usize, 1024, 3373] {
        sem::set_semaphores(sem_names_n(n)).expect("semaphores");
        let fx = Fixture::with_support(20_000, 32, 8, 8);
        let mut v = fx.vis0.clone();
        let t = Instant::now();
        strategy_serial(&fx, &mut v);
        let serial = t.elapsed().as_secs_f64();

        let mut v = fx.vis0.clone();
        let t = Instant::now();
        strategy_rows(&fx, &mut v, threads);
        let par = t.elapsed().as_secs_f64();
        sem::delete_semaphores();

        println!("{:>10} {:>10.4} {:>12.4} {:>9.2}x", n, serial, par, serial / par);
        curve.push((n, serial / par));
    }
    println!("pipeline installs 3373 (ClassFacetMachine.py:175)");
    let _ = curve;
}

#[test]
fn the_cost_of_the_row_semaphore_protocol() {
    let _serial = sem_guard();
    // Before proposing to remove the row lock, measure what it costs.  The kernel
    // takes one `sem_wait`/`sem_post` pair per row per task (`degrid.rs:249`), so a
    // chunk with R rows and K facets pays K*R lock pairs; the question is whether that
    // is a rounding error against a ~0.7 s task or a real fraction of it.
    //
    // `n_semaphores = 3373` as the pipeline installs (`ClassFacetMachine.py:175`).
    let per_thread = 200_000usize;
    println!("\n--- row semaphore cost (3373 locks, POSIX named) ---");
    println!("{:>8} {:>14} {:>16}", "threads", "ns per lock", "locks/s (total)");
    for nthreads in [1usize, 4, 8] {
        sem::set_semaphores(sem_names_n(3373)).expect("semaphores");
        let state = sem::snapshot().expect("snapshot");
        let total = per_thread * nthreads;
        let t = Instant::now();
        std::thread::scope(|scope| {
            for tid in 0..nthreads {
                let st = state.clone();
                scope.spawn(move || {
                    for i in 0..per_thread {
                        // rows interleave across threads, so they meet on the same
                        // lock objects the way two facets meeting on one row do
                        let row = (i * nthreads + tid) % 4096;
                        let _g = sem::RowLock::acquire(&st, row);
                    }
                });
            }
        });
        let dt = t.elapsed().as_secs_f64();
        println!("{:>8} {:>14.1} {:>16.3e}", nthreads, dt / total as f64 * 1e9,
                 total as f64 / dt);
        sem::delete_semaphores();
    }
}

#[test]
fn shared_row_set_versus_disjoint_rows() {
    let _serial = sem_guard();
    // The micro-benchmark above measured the lock's *cost* under a pattern where
    // collisions between independent rows are rare.  It does not model the real
    // chunk: every facet task is handed the **same** `mapping`, so all K tasks walk
    // the same rows in the same order and arrive at the same lock together.  If they
    // stay in lock-step, the per-lock cost is irrelevant and the *contention
    // probability* is everything -- and no per-lock benchmark can see that.
    //
    // A = `par_iter` over facets, one shared mapping (what the pipeline runs).
    // C = disjoint row ranges, each thread walking all facets (no shared rows).
    //
    // Pre-registered expectation: A is worse than C, by roughly the fraction of time
    // spent inside the locked region (~25 % gap at 8 threads in the earlier small
    // fixture), and **not** a collapse.  A collapse would mean lock-step serialisation
    // dominates and row ownership is required.
    sem::set_semaphores(sem_names_n(3373)).expect("semaphores");
    let fx = Fixture::with_support(20_000, 32, 64, 8);
    let mut v = fx.vis0.clone();
    let t = Instant::now();
    strategy_serial(&fx, &mut v);
    let serial = t.elapsed().as_secs_f64();
    println!("\n--- same row set (A) vs disjoint rows (C): serial {:.3}s, 4 physical cores ---",
             serial);
    println!("{:>8} {:>12} {:>12} {:>10}", "threads", "A shared", "C disjoint", "C/A");
    for n in [1usize, 2, 4, 8] {
        let mut v = fx.vis0.clone();
        let t = Instant::now();
        strategy_locks(&fx, &mut v, n);
        let a = serial / t.elapsed().as_secs_f64();

        let mut v = fx.vis0.clone();
        let t = Instant::now();
        strategy_rows(&fx, &mut v, n);
        let c = serial / t.elapsed().as_secs_f64();

        println!("{:>8} {:>11.2}x {:>11.2}x {:>9.2}", n, a, c, c / a);
    }
    sem::delete_semaphores();
}

/// Price the row partition (strategy C) at the **pipeline's own chunk shape**, and check
/// the determinism that is the reason to move to it.
///
/// The synthetic fixture above (20,000 rows x 32 chan x 16 facets) is compute-heavy
/// relative to its `vis`; the pipeline's chunk is the opposite -- 43,493 rows x 79 MS
/// channels x n_corr 4 is **110 MB of complex64 vis a call** (`Reading next data chunk in
/// [0, 43493] rows`, "with 79 channels"), which is why the ladder is bandwidth-bound and
/// why the accumulation strategy is worth re-pricing at that shape rather than assuming
/// the synthetic curve transfers.
///
/// `strategy_buffers` is deliberately **not** run here: at 143 facets it would want
/// 143 x 110 MB, and it is already measured not to scale (0.81x).
///
/// `#[ignore]` because the serial baseline is a real run, not a fixture check -- run it
/// with `cargo test --release -- --ignored --nocapture` when the numbers are wanted.
#[test]
#[ignore = "on-demand pricing: the pipeline-shaped serial baseline takes minutes"]
fn the_pipeline_shaped_fixture_prices_the_row_partition() {
    let _serial = sem_guard();
    sem::set_semaphores(sem_names()).expect("semaphores");
    let threads = 8usize;

    for n_facets in [16usize, 48] {
        let fx = Fixture::new(43_493, 79, n_facets);
        println!(
            "\n--- pipeline-shaped fixture: {} rows, {} chan, {} corr, {} facets ({:.0} MB vis) ---",
            fx.n_rows,
            fx.n_chan,
            fx.n_corr,
            fx.facets.len(),
            (fx.vis_len() * std::mem::size_of::<Complex32>()) as f64 / 1e6
        );

        let mut serial = fx.vis0.clone();
        let t = Instant::now();
        strategy_serial(&fx, &mut serial);
        let t_serial = t.elapsed().as_secs_f64();

        let mut a1 = fx.vis0.clone();
        let ta = Instant::now();
        strategy_locks(&fx, &mut a1, threads);
        let t_a = ta.elapsed().as_secs_f64();

        let mut c1 = fx.vis0.clone();
        let tc = Instant::now();
        strategy_rows(&fx, &mut c1, threads);
        let t_c = tc.elapsed().as_secs_f64();

        // Determinism: the same call twice.  A is expected to differ (lock order),
        // C is expected to be byte-identical -- that is the whole point of the move.
        let mut a2 = fx.vis0.clone();
        strategy_locks(&fx, &mut a2, threads);
        let mut c2 = fx.vis0.clone();
        strategy_rows(&fx, &mut c2, threads);

        println!("serial                {:>9.3}s", t_serial);
        println!("A locks       8 thr   {:>9.3}s  {:.2}x  repeat identical: {}", t_a, t_serial / t_a, a1 == a2);
        println!("C rows        8 thr   {:>9.3}s  {:.2}x  repeat identical: {}", t_c, t_serial / t_c, c1 == c2);
        println!("C vs A speedup        {:>9.2}x", t_a / t_c);
        println!("A vs serial (rel)     {:.3e}", max_rel_diff(&serial, &a1));
        println!("C vs serial (rel)     {:.3e}", max_rel_diff(&serial, &c1));
        assert!(max_rel_diff(&serial, &c1) < 1e-5, "C disagrees with serial");
    }
    sem::delete_semaphores();
}

/// Strategy D — `n_slices` private `vis` partials, each a **contiguous group of tasks**
/// accumulated sequentially, combined in slice order.
///
/// This is the candidate the 2026-09-21 experiment did not test.  Strategy B above gives
/// every facet its own buffer (0.81x: `K x vis` of allocation, zeroing and reduce traffic);
/// D bounds that by making the slice count a property of the **task list**, not of the pool
/// or of `K`.  Because the slice order fixes the summation order, D is deterministic and
/// **pool-width independent** — the two properties `app.*` has never had — without
/// reordering the kernel's inner loop.
///
/// It costs `n_slices x vis` of memory and `2 x n_slices x vis` of traffic a call (the
/// zeroing and the reduce), which is the whole question at the pipeline's shape, where one
/// `vis` is 110 MB: 8 slices is 880 MB.
fn strategy_slices(fx: &Fixture, vis: &mut [Complex32], threads: usize, n_slices: usize) {
    let n_slices = n_slices.max(1).min(fx.facets.len());
    let per = fx.facets.len().div_ceil(n_slices);
    let pool = pool(threads);
    let mut partials: Vec<Vec<Complex32>> = (0..n_slices)
        .map(|_| vec![Complex32::new(0.0, 0.0); fx.vis_len()])
        .collect();
    pool.install(|| {
        partials.par_iter_mut().enumerate().for_each(|(s, buf)| {
            let hi = ((s + 1) * per).min(fx.facets.len());
            for i in (s * per)..hi {
                fx.run_facet(buf, &fx.mapping, i);
            }
        });
    });
    for buf in &partials {
        for (dst, src) in vis.iter_mut().zip(buf.iter()) {
            *dst += *src;
        }
    }
}

/// Price D against A and C at the pipeline's chunk shape, at several slice counts, and
/// check the three properties that decide it: speed, repeat-determinism, and memory.
#[test]
#[ignore = "on-demand pricing: the pipeline-shaped serial baseline takes minutes"]
fn the_sliced_partials_are_priced_against_the_locks_and_the_row_partition() {
    let _serial = sem_guard();
    sem::set_semaphores(sem_names()).expect("semaphores");
    let threads = 8usize;

    for n_facets in [16usize, 48] {
        let fx = Fixture::new(43_493, 79, n_facets);
        let vis_mb = (fx.vis_len() * std::mem::size_of::<Complex32>()) as f64 / 1e6;
        println!(
            "\n--- pipeline shape: {} rows, {} chan, {} facets, {:.0} MB vis ---",
            fx.n_rows,
            fx.n_chan,
            fx.facets.len(),
            vis_mb
        );

        let mut serial = fx.vis0.clone();
        let t = Instant::now();
        strategy_serial(&fx, &mut serial);
        let t_serial = t.elapsed().as_secs_f64();

        let mut a1 = fx.vis0.clone();
        let t = Instant::now();
        strategy_locks(&fx, &mut a1, threads);
        let t_a = t.elapsed().as_secs_f64();

        let mut c1 = fx.vis0.clone();
        let t = Instant::now();
        strategy_rows(&fx, &mut c1, threads);
        let t_c = t.elapsed().as_secs_f64();

        println!(
            "{:>10} {:>9} {:>8} {:>10} {:>10}",
            "arm", "secs", "speedup", "vs serial", "repeat=="
        );
        println!(
            "{:>10} {:>9.3} {:>7.2}x {:>10.1e} {:>10}",
            "A locks",
            t_a,
            t_serial / t_a,
            max_rel_diff(&serial, &a1),
            a1 == {
                let mut a2 = fx.vis0.clone();
                strategy_locks(&fx, &mut a2, threads);
                a2
            }
        );
        println!(
            "{:>10} {:>9.3} {:>7.2}x {:>10.1e} {:>10}",
            "C rows",
            t_c,
            t_serial / t_c,
            max_rel_diff(&serial, &c1),
            c1 == {
                let mut c2 = fx.vis0.clone();
                strategy_rows(&fx, &mut c2, threads);
                c2
            }
        );
        for n_slices in [4usize, 8, 16] {
            let mut d1 = fx.vis0.clone();
            let t = Instant::now();
            strategy_slices(&fx, &mut d1, threads, n_slices);
            let t_d = t.elapsed().as_secs_f64();
            let mut d2 = fx.vis0.clone();
            strategy_slices(&fx, &mut d2, threads, n_slices);
            println!(
                "{:>10} {:>9.3} {:>7.2}x {:>10.1e} {:>10}   ({:.0} MB buffers)",
                format!("D s={}", n_slices),
                t_d,
                t_serial / t_d,
                max_rel_diff(&serial, &d1),
                d1 == d2,
                vis_mb * n_slices as f64
            );
            assert!(max_rel_diff(&serial, &d1) < 1e-5, "D disagrees with serial");
        }
    }
    sem::delete_semaphores();
}

/// DDFacet#154: what a block's fixed cost is, in units of one visibility's work.
///
/// The degrid batch weights each block `rows * channels + setup` to cut its ranges.  This
/// fits `time = a * blocks + b * visibilities` on synthetic maps (one facet, one thread) at
/// several CF supports, prints `a / b` (the setup in visibilities) against the support area
/// times polarisations, and prices the per-call walk over block headers (`BlockMap::blocks`)
/// that every range pays to reach its own blocks.  On demand:
/// `cargo test --release block_setup_cost -- --ignored --nocapture`.
#[test]
#[ignore = "on-demand pricing (DDFacet#154): prints the fitted block setup cost"]
fn block_setup_cost_in_visibilities_and_the_header_walk() {
    let _serial = sem_guard();
    sem::set_semaphores(sem_names()).expect("semaphores");
    let n_rows = 20_000usize;
    // (rows per block, channels): the blocks-versus-visibilities mix
    let shapes = [(1usize, 4usize), (1, 32), (2, 8), (8, 4), (8, 32), (30, 4), (30, 64)];
    for support in [5usize, 9, 15] {
        let mut fx = Fixture::with_support(n_rows, 64, 1, support);
        let mut rows: Vec<(f64, f64, f64)> = Vec::new(); // (blocks, vis, seconds)
        for &(block_rows, n_chan) in &shapes {
            fx.n_chan = n_chan;
            fx.freqs = (0..n_chan).map(|c| 1.0e9 + 1.0e6 * c as f64).collect();
            fx.chan_mapping = (0..n_chan).map(|c| (c % fx.n_grid_chan) as i32).collect();
            fx.mapping = build_mapping(n_rows, n_chan, block_rows);
            fx.vis0 = vec![Complex32::new(1.0, 0.5); fx.vis_len()];
            let mut best = f64::MAX;
            for _ in 0..3 {
                let mut vis = fx.vis0.clone();
                let t = Instant::now();
                fx.run_facet(&mut vis, &fx.mapping, 0);
                best = best.min(t.elapsed().as_secs_f64());
            }
            rows.push((n_rows.div_ceil(block_rows) as f64, (n_rows * n_chan) as f64, best));
        }
        // least squares for t = a*blocks + b*vis (2x2 normal equations)
        let (mut sbb, mut sbv, mut svv, mut sbt, mut svt) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for &(b, v, t) in &rows {
            // weight by 1/t so the relative error is what is minimised
            let w = 1.0 / (t * t);
            sbb += w * b * b;
            sbv += w * b * v;
            svv += w * v * v;
            sbt += w * b * t;
            svt += w * v * t;
        }
        let det = sbb * svv - sbv * sbv;
        let a = (sbt * svv - svt * sbv) / det;
        let b = (sbb * svt - sbv * sbt) / det;
        println!(
            "support {:>2} (area x pol = {:>4}): a = {:>7.1} ns/block, b = {:>6.2} ns/vis, setup = {:>6.1} vis",
            support,
            support * support * 4,
            a * 1e9,
            b * 1e9,
            a / b
        );
        for &(bl, v, t) in &rows {
            println!("    blocks {:>6} vis {:>9} {:>8.4}s fit {:>8.4}s", bl, v, t, a * bl + b * v);
        }
    }

    // the walk over block headers every range pays: 200k blocks, ~1.6 channel spans of 4 rows
    let map = build_mapping(800_000, 4, 4);
    let bm = crate::blockmap::BlockMap::parse(&map).unwrap();
    let t = Instant::now();
    let mut acc = 0usize;
    for _ in 0..20 {
        for (i, b) in bm.blocks().enumerate() {
            if i < 7 {
                continue;
            }
            acc = acc.wrapping_add(std::hint::black_box(b.is_ok() as usize));
        }
    }
    let per = t.elapsed().as_secs_f64() / 20.0 / bm.n_blocks() as f64;
    println!("header walk: {:.2} ns/block over {} blocks (acc {})", per * 1e9, bm.n_blocks(), acc);
    sem::delete_semaphores();
}
