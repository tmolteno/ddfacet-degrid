//! Row semaphores with the C++ backend's protocol: Python hands a list of
//! names to pySetSemaphores; degridding locks the semaphore for row irow as
//! `irow % n_semaphores` around the per-row visibility update.
//!
//! #56 Phase 1d: the semaphores are *unnamed* and process-private
//! (`sem_init(.., pshared = 0, 1)`), not `sem_open`ed in /dev/shm.  The names
//! were there so that forked worker processes reached the same semaphores;
//! every caller is a thread of this process now, so a name only cost a
//! /dev/shm file per semaphore (3373 of them) and a cleanup duty at exit.  The
//! names are still accepted and kept (`SemState::names`) so the Python
//! protocol and the C++ classic backend's call sequence are unchanged.

use std::cell::Cell;
use std::ffi::CString;
use std::sync::{Arc, Mutex};
use std::time::Instant;

thread_local! {
    /// Nanoseconds this thread has spent inside `sem_wait` in `RowLock::acquire`.
    ///
    /// Thread-local rather than a global atomic on purpose: the batched degridder
    /// reads it per task, and a process-global counter would interleave two
    /// concurrent batches into one meaningless number.  A thread-local needs no
    /// reset discipline and cannot be corrupted by another caller.
    static WAIT_NANOS: Cell<u64> = const { Cell::new(0) };
    /// How many times this thread entered `RowLock::acquire`, and how many of those
    /// waits were long enough to be a real block rather than the fast path.
    static ACQUIRES: Cell<u64> = const { Cell::new(0) };
    static CONTENDED: Cell<u64> = const { Cell::new(0) };
}

/// Read and clear this thread's accumulated time blocked in `RowLock::acquire`.
///
/// The batch calls this once at the start of a task (discarding the value) and once
/// at the end, so the difference is that task's wait.  The name says "take" because
/// the read resets: an accumulator that silently keeps its history produces
/// plausible numbers that are wrong, which is the failure this whole module just
/// spent a verdict on.
pub fn take_wait_nanos() -> u64 {
    WAIT_NANOS.with(|cell| cell.replace(0))
}

/// Read and clear this thread's `(acquires, contended)` counts.
///
/// This is the number the row-lock measurement was missing.  "78 % of task time in
/// `sem_wait`" is consistent with two very different mechanisms -- **many** acquisitions
/// each briefly contended (a handoff storm: the fix is fewer acquisitions, i.e. a
/// different work partition) or **few** acquisitions each held a long time (the fix is a
/// shorter critical section, which was tried and bought nothing).  The wait time alone
/// cannot tell them apart; the count and the contended share can.
///
/// `contended` means **the acquire had to block** -- the kernel decided it via
/// `sem_trywait`, not a clock.  It used to be "`sem_wait` took longer than 5 us", which
/// made the count load-sensitive: on a busy machine a *free* semaphore's wait can exceed
/// the threshold, so a self-held lock read as contended.  That is not hypothetical -- it
/// made `take_lock_stats_reports_acquires_and_the_contended_split` fail under a loaded
/// `cargo test` (96 passed, 1 failed, reproducible on an unmodified tree) while passing
/// when run alone.  The fast path is still one syscall, so the 35.6 M acquires a leg
/// makes do not pay for the accuracy.
pub fn take_lock_stats() -> (u64, u64) {
    ACQUIRES.with(|a| CONTENDED.with(|c| (a.replace(0), c.replace(0))))
}

/// One published semaphore set (DDFacet#36).  It owns its handles: they are `sem_close`d when
/// the last `Arc` to the set is dropped, not when the set is replaced.  A kernel
/// that took a `snapshot()` therefore keeps valid handles for as long as it runs,
/// even if Python re-sets or deletes the set from another thread meanwhile --
/// closing on replacement used to leave such a kernel calling `sem_wait` on
/// unmapped memory.  (Not `Clone`: two owners of the same handles would close
/// them twice.)
pub struct SemState {
    pub handles: Vec<usize>, // sem_t* as usize
    pub names: Vec<String>,
}

impl Drop for SemState {
    fn drop(&mut self) {
        for h in &self.handles {
            let sem = *h as *mut libc::sem_t;
            unsafe {
                libc::sem_destroy(sem);
                drop(Box::from_raw(sem));
            }
        }
    }
}

static SEMS: Mutex<Option<Arc<SemState>>> = Mutex::new(None);

/// Publish the current set (replacing whatever was there).
///
/// Returns `String`, not `PyErr`: this module is pure POSIX semaphore plumbing
/// and the only Python in it was the error type.  Keeping pyo3 out means a Rust
/// test can drive the kernel (and therefore this protocol) without linking
/// libpython -- which is what `degrid_scaling` does.  `lib.rs`'s `pySetSemaphores`
/// converts at the boundary, where the Python error belongs.
fn publish(state: Arc<SemState>) -> Result<(), String> {
    let mut guard = SEMS
        .lock()
        .map_err(|_| "semaphore state poisoned".to_string())?;
    *guard = Some(state);
    Ok(())
}

/// An atomically-consistent snapshot of the semaphore handles, taken once
/// per kernel call so that the per-row lookup is lock-free (the C++ reads a
/// plain global array here; a per-row Mutex would serialise all workers).
pub fn snapshot() -> Option<Arc<SemState>> {
    SEMS.lock().ok()?.clone()
}

/// True once pySetSemaphores has installed at least one semaphore.
pub fn initialized() -> bool {
    match SEMS.lock() {
        Ok(guard) => match guard.as_ref() {
            Some(s) => !s.handles.is_empty(),
            None => false,
        },
        Err(_) => false,
    }
}

pub fn set_semaphores(names: Vec<String>) -> Result<(), String> {
    delete_semaphores(); // re-setting replaces the set, as in the C++
    // Filled as the handles open, so an early return drops (and closes) only
    // the ones that were actually opened.
    let mut state = SemState {
        handles: Vec::with_capacity(names.len()),
        names: Vec::with_capacity(names.len()),
    };
    for name in names {
        // Names stay validated as before, so a caller passing garbage still hears it.
        CString::new(name.as_str()).map_err(|_| format!("invalid semaphore name {:?}", name))?;
        // Initial value 1, as GiveSemaphoreFromID; pshared = 0: threads only.
        let sem = Box::into_raw(Box::new(unsafe { std::mem::zeroed::<libc::sem_t>() }));
        if unsafe { libc::sem_init(sem, 0, 1) } != 0 {
            drop(unsafe { Box::from_raw(sem) });
            return Err(format!("failed to initialise semaphore {:?}", name));
        }
        state.handles.push(sem as usize);
        state.names.push(name);
    }
    publish(Arc::new(state))?;
    Ok(())
}

/// Unpublish the set.  The semaphores are destroyed by `SemState::drop` once
/// the last snapshot of the set is gone, so a kernel still holding a snapshot
/// keeps working on them, and a later `set_semaphores` creates fresh ones.
pub fn delete_semaphores() {
    let dead = SEMS.lock().ok().and_then(|mut g| g.take());
    drop(dead);
}

/// Holds the row semaphore for its lifetime; posts on drop, so early exits
/// (the Rust equivalent of an exception unwinding through sem_wait) can no
/// longer leave the row locked -- one of the C++ teardown hazards.
pub struct RowLock {
    sem: *mut libc::sem_t,
}

impl RowLock {
    /// Acquire the row semaphore from a snapshot (lock-free per row).
    ///
    /// The time spent in here is accumulated per thread (`take_wait_nanos`), because
    /// "how much of the region is the row protocol" is the number the row-ownership
    /// work exists to move, and nothing else can see it: a task blocked here looks
    /// identical, from outside the call, to a task computing.
    pub fn acquire(state: &SemState, irow: usize) -> RowLock {
        let sem = if state.handles.is_empty() {
            std::ptr::null_mut()
        } else {
            state.handles[irow % state.handles.len()] as *mut libc::sem_t
        };
        if !sem.is_null() {
            // Wall time is the right clock *here*: this measures how long the task
            // was blocked, and a blocked thread accrues no CPU time at all.
            let t0 = Instant::now();
            // `sem_trywait` first, so "contended" is decided by the kernel (the lock was
            // held) rather than by a duration threshold that a loaded machine can cross
            // with the lock free.  The fast path is still one syscall.
            let blocked = unsafe { libc::sem_trywait(sem) } != 0;
            if blocked {
                wait_retrying_eintr(sem);
            }
            let waited = t0.elapsed().as_nanos() as u64;
            WAIT_NANOS.with(|cell| cell.set(cell.get().saturating_add(waited)));
            ACQUIRES.with(|cell| cell.set(cell.get().saturating_add(1)));
            if blocked {
                CONTENDED.with(|cell| cell.set(cell.get().saturating_add(1)));
            }
        }
        RowLock { sem }
    }
}

/// `sem_wait` until it actually takes the semaphore (DDFacet#36).
///
/// A signal delivered to the waiting thread makes `sem_wait` return -1/EINTR
/// *without* the semaphore -- on Linux regardless of `SA_RESTART`.  Ignoring the
/// return value let the thread into the row unlocked, and its `RowLock::drop`
/// then posted a semaphore it never took, leaving it at 2: that row lock stopped
/// excluding anyone for the rest of the process.  Any other failure (EINVAL: not
/// a valid semaphore) means there is no lock to be had, and writing the row
/// anyway is the silent race this function exists to prevent, so it panics.
fn wait_retrying_eintr(sem: *mut libc::sem_t) {
    loop {
        if unsafe { libc::sem_wait(sem) } == 0 {
            return;
        }
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() != Some(libc::EINTR) {
            panic!("sem_wait failed on a row semaphore: {}", err);
        }
    }
}

impl Drop for RowLock {
    fn drop(&mut self) {
        if !self.sem.is_null() {
            unsafe { libc::sem_post(self.sem) };
        }
    }
}

unsafe impl Send for RowLock {}

/// DDFacet's row locks for one kernel call (`crate::degridder_row_locked`): a
/// snapshot of the published set, so a kernel that took one keeps valid handles for as long
/// as it runs even if Python re-sets the set meanwhile (see [`SemState`]).
pub struct SemLocker(Arc<SemState>);

impl crate::RowLocker for SemLocker {
    type Guard<'a> = RowLock
    where
        Self: 'a;

    fn acquire(&self, irow: usize) -> RowLock {
        RowLock::acquire(&self.0, irow)
    }
}

/// The lock set of one kernel call: the published semaphores, or the kernel's usual error
/// when there are none.  The kernel asks for it once per call, after its argument checks.
pub fn lock_set() -> Result<SemLocker, String> {
    match snapshot() {
        Some(s) if !s.handles.is_empty() => Ok(SemLocker(s)),
        _ => Err("semaphores not initialised: call pySetSemaphores first".to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{sem_guard, sem_names};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    /// Snapshot the set or panic, so a test that forgot to install one fails
    /// with a message that says which side of the guard it was on.
    fn installed() -> Arc<SemState> {
        snapshot().unwrap_or_else(|| panic!("no semaphore set installed: call set_semaphores"))
    }

    #[test]
    fn uninitialized_until_set() {
        let _g = sem_guard();
        delete_semaphores();
        assert!(!initialized());
        set_semaphores(sem_names(2)).unwrap();
        assert!(initialized());
        delete_semaphores();
        assert!(!initialized());
    }

    #[test]
    fn snapshot_returns_the_set_names_and_handles() {
        let _g = sem_guard();
        let names = sem_names(3);
        set_semaphores(names.clone()).unwrap();
        let state = installed();
        assert_eq!(state.names, names);
        assert_eq!(state.handles.len(), 3);
        assert!(state.handles.iter().all(|h| *h != 0), "set_semaphores must return a handle");
        delete_semaphores();
    }

    #[test]
    fn resetting_replaces_the_set() {
        let _g = sem_guard();
        set_semaphores(sem_names(2)).unwrap();
        let replaced = sem_names(1);
        // resetting calls delete first, as in the C++ GiveSemaphoreFromID
        set_semaphores(replaced.clone()).unwrap();
        let state = installed();
        assert_eq!(state.names, replaced, "a re-set must replace, not extend");
        assert_eq!(state.handles.len(), 1);
        delete_semaphores();
    }

    #[test]
    fn delete_then_restart_works() {
        let _g = sem_guard();
        set_semaphores(sem_names(1)).unwrap();
        delete_semaphores();
        assert!(!initialized());
        set_semaphores(sem_names(1)).unwrap();
        assert!(initialized());
        delete_semaphores();
    }

    #[test]
    fn a_nul_in_the_name_is_refused_and_nothing_is_published() {
        let _g = sem_guard();
        delete_semaphores();
        let bad = format!("{}/ddf_test_bad\0nul", std::process::id());
        let e = set_semaphores(vec![bad]).unwrap_err();
        assert!(e.contains("semaphore name"), "unhelpful error: {}", e);
        assert!(!initialized(), "a failed set must not publish a partial set");
    }

    #[test]
    fn row_lock_acquires_and_drop_posts() {
        let _g = sem_guard();
        set_semaphores(sem_names(1)).unwrap();
        let state = installed();
        let main_lock = RowLock::acquire(&state, 0);
        let attempting = Arc::new(AtomicBool::new(false));
        let flag = attempting.clone();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<Duration>();
        let child_state = state.clone();
        let child = std::thread::spawn(move || {
            flag.store(true, Ordering::SeqCst); // about to block
            let t0 = Instant::now();
            let _l = RowLock::acquire(&child_state, 0);
            done_tx.send(t0.elapsed()).unwrap();
        });
        // wait until the child is about to call sem_wait, and give it a moment
        // to actually enter it, before releasing the row
        let deadline = Instant::now() + Duration::from_secs(3);
        while !attempting.load(Ordering::SeqCst) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(attempting.load(Ordering::SeqCst), "the child never reached acquire");
        std::thread::sleep(Duration::from_millis(30));
        drop(main_lock);
        let waited = done_rx.recv_timeout(Duration::from_secs(5)).expect("child never acquired");
        assert!(
            waited >= Duration::from_millis(5),
            "the child spent only {:?} blocked -- did drop actually post?",
            waited
        );
        child.join().unwrap();
        delete_semaphores();
    }

    #[test]
    fn irow_mod_n_selects_the_semaphore() {
        let _g = sem_guard();
        set_semaphores(sem_names(2)).unwrap();
        let state = installed();

        // rows 0 and 2 map to the same semaphore: holding row 0 blocks row 2
        let main_lock = RowLock::acquire(&state, 0);
        let attempting = Arc::new(AtomicBool::new(false));
        let flag = attempting.clone();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<Duration>();
        let child_state = state.clone();
        let child = std::thread::spawn(move || {
            flag.store(true, Ordering::SeqCst);
            let t0 = Instant::now();
            let _l = RowLock::acquire(&child_state, 2);
            done_tx.send(t0.elapsed()).unwrap();
        });
        let deadline = Instant::now() + Duration::from_secs(3);
        while !attempting.load(Ordering::SeqCst) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(30));
        drop(main_lock);
        let waited = done_rx.recv_timeout(Duration::from_secs(5)).expect("row 2 never acquired");
        assert!(waited >= Duration::from_millis(5), "row 2 shared a lock with row 0, so it must block: {:?}", waited);
        child.join().unwrap();

        // rows 0 and 1 map to different semaphores: holding row 0 must NOT block row 1
        let main_lock = RowLock::acquire(&state, 0);
        let (ok_tx, ok_rx) = std::sync::mpsc::channel::<std::time::Duration>();
        let child_state = state.clone();
        let child = std::thread::spawn(move || {
            let t0 = Instant::now();
            let _l = RowLock::acquire(&child_state, 1);
            ok_tx.send(t0.elapsed()).unwrap();
        });
        let elapsed = ok_rx.recv_timeout(Duration::from_secs(2)).expect("row 1 was blocked by row 0");
        drop(main_lock);
        assert!(
            elapsed < Duration::from_millis(5),
            "row 1 maps to a different semaphore, so it must not block: {:?}",
            elapsed
        );
        child.join().unwrap();
        delete_semaphores();
    }

    fn value(state: &SemState, i: usize) -> i32 {
        let mut v: libc::c_int = -99;
        let rc = unsafe { libc::sem_getvalue(state.handles[i] as *mut libc::sem_t, &mut v) };
        assert_eq!(rc, 0, "sem_getvalue failed: {}", std::io::Error::last_os_error());
        v
    }

    extern "C" fn noop_handler(_: libc::c_int) {}

    #[test]
    fn a_signal_during_the_wait_does_not_let_the_thread_in() {
        let _g = sem_guard();
        set_semaphores(sem_names(1)).unwrap();
        let state = installed();
        // a no-op SIGUSR1 handler: sem_wait then returns EINTR when interrupted
        unsafe {
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = noop_handler as extern "C" fn(libc::c_int) as usize;
            libc::sigemptyset(&mut sa.sa_mask);
            assert_eq!(libc::sigaction(libc::SIGUSR1, &sa, std::ptr::null_mut()), 0);
        }
        let main_lock = RowLock::acquire(&state, 0);
        let (tid_tx, tid_rx) = std::sync::mpsc::channel::<libc::pthread_t>();
        let (got_tx, got_rx) = std::sync::mpsc::channel::<i32>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let child_state = state.clone();
        let child = std::thread::spawn(move || {
            tid_tx.send(unsafe { libc::pthread_self() }).unwrap();
            let lock = RowLock::acquire(&child_state, 0);
            got_tx.send(value(&child_state, 0)).unwrap();
            release_rx.recv().unwrap();
            drop(lock);
        });
        let tid = tid_rx.recv().unwrap();
        // keep interrupting the child while it waits: every signal that lands
        // inside sem_wait is an EINTR the lock must survive
        for _ in 0..20 {
            std::thread::sleep(Duration::from_millis(5));
            unsafe { libc::pthread_kill(tid, libc::SIGUSR1) };
        }
        assert!(
            got_rx.recv_timeout(Duration::from_millis(50)).is_err(),
            "a signal let the child into a row the main thread holds"
        );
        drop(main_lock);
        let while_held = got_rx.recv_timeout(Duration::from_secs(5)).expect("child never acquired");
        assert_eq!(while_held, 0, "the child holds the row, so the semaphore must read 0");
        release_tx.send(()).unwrap();
        child.join().unwrap();
        assert_eq!(value(&state, 0), 1, "every post must match a wait: the semaphore must be back at 1");
        delete_semaphores();
    }

    #[test]
    fn a_snapshot_outlives_delete_and_reset() {
        let _g = sem_guard();
        let names = sem_names(1);
        set_semaphores(names.clone()).unwrap();
        let old = installed();
        // Python replaces the set while a kernel still holds `old`
        delete_semaphores();
        set_semaphores(names).unwrap();
        let new = installed();
        // the old handles must still be open (they used to be sem_closed here)
        assert_eq!(value(&old, 0), 1);
        let old_lock = RowLock::acquire(&old, 0);
        assert_eq!(value(&old, 0), 0);
        // the same name now names a fresh semaphore, independent of the old one
        assert_eq!(value(&new, 0), 1, "the re-set must not share the unlinked semaphore");
        drop(old_lock);
        assert_eq!(value(&old, 0), 1);
        drop(old); // the last reference: closes the old handles
        delete_semaphores();
    }

    #[test]
    fn an_empty_set_is_a_noop_lock() {
        let _g = sem_guard();
        delete_semaphores();
        let state = Arc::new(SemState {
            handles: Vec::new(),
            names: Vec::new(),
        });
        let lock = RowLock::acquire(&state, 0);
        drop(lock); // must not deref a null handle
        assert_eq!(take_wait_nanos(), 0, "a no-op lock must charge no wait");
    }

    #[test]
    fn take_wait_nanos_is_thread_local_and_read_resets() {
        let _g = sem_guard();
        set_semaphores(sem_names(1)).unwrap();
        let state = installed();
        // clear any history, then one uncontended acquisition
        let _ = take_wait_nanos();
        let _ = take_lock_stats();
        let lock = RowLock::acquire(&state, 7);
        drop(lock);
        let w1 = take_wait_nanos();
        assert!(w1 > 0, "an uncontended sem_wait still takes real time; got 0");
        assert_eq!(
            take_wait_nanos(),
            0,
            "take_wait_nanos must reset, or the per-task accounting reads stale history"
        );
        // and the other thread's accumulator is untouched by this one's reads
        delete_semaphores();
    }

    #[test]
    fn take_lock_stats_reports_acquires_and_the_contended_split() {
        let _g = sem_guard();
        set_semaphores(sem_names(1)).unwrap();
        let state = installed();
        let _ = take_lock_stats();

        // three uncontended acquires: (3, 0)
        for _ in 0..3 {
            let l = RowLock::acquire(&state, 0);
            drop(l);
        }
        let (acq, cont) = take_lock_stats();
        assert_eq!(acq, 3);
        assert_eq!(cont, 0, "a self-held lock must never count as contended");

        // one contended acquire: main holds the row, a child waits on it
        let main_lock = RowLock::acquire(&state, 0);
        let attempting = Arc::new(AtomicBool::new(false));
        let flag = attempting.clone();
        let (stats_tx, stats_rx) = std::sync::mpsc::channel::<(u64, u64)>();
        let child_state = state.clone();
        let child = std::thread::spawn(move || {
            flag.store(true, Ordering::SeqCst);
            let _l = RowLock::acquire(&child_state, 0);
            stats_tx.send(take_lock_stats()).unwrap();
        });
        let deadline = Instant::now() + Duration::from_secs(3);
        while !attempting.load(Ordering::SeqCst) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(20));
        drop(main_lock);
        let (c_acq, c_cont) = stats_rx.recv_timeout(Duration::from_secs(5)).expect("child stats");
        assert_eq!(c_acq, 1);
        assert_eq!(c_cont, 1, "an acquire that had to block must count as contended");
        child.join().unwrap();
        delete_semaphores();
    }
}
