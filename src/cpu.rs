//! Thread CPU time, which is **not** wall time -- and the distinction cost a verdict.
//!
//! The batched degridder's first version timed each task with
//! `std::time::Instant`, called the sum "task CPU", and divided it by the region's
//! wall time to get a "width".  `Instant` is a wall clock: a task blocked in
//! `sem::RowLock::acquire` for 90 % of its life still accumulates 90 % of that time,
//! so the ratio reported ~7.8 of 8 whether eight threads were computing or eight
//! threads were queueing for one semaphore.  It was read as "the region is parallel"
//! and the lock hypothesis was dropped on the strength of it.
//!
//! The cross-check that caught it is the one to keep: in a ten-second window
//! containing a batch call, `sum(task durations)` grew by ~100 s while the process
//! tree consumed **10 CPU-seconds**.  A ratio of two durations is only as meaningful
//! as the units claimed for them, so the unit is now taken from the kernel rather
//! than assumed.
//!
//! `CLOCK_THREAD_CPUTIME_ID` advances only while *this* thread is on a CPU: blocked
//! time is excluded, and so is time the thread was descheduled.  It therefore counts
//! work done, not latency endured, which is what a parallelism ratio needs.

/// Nanoseconds of CPU consumed by the calling thread.
///
/// Returns 0 if the kernel refuses the clock, which cannot happen for
/// `CLOCK_THREAD_CPUTIME_ID` with a valid buffer -- and is deliberately not
/// papered over: a zero reading makes the reported width collapse to ~0, which is
/// visibly *not* a real measurement, rather than a plausible 1.0 that would be
/// mistaken for a serialised region.
pub fn thread_cpu_nanos() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid, writable `timespec` for the duration of the call and
    // the clock id is a compile-time constant.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    if rc != 0 || ts.tv_sec < 0 || ts.tv_nsec < 0 {
        return 0;
    }
    (ts.tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(ts.tv_nsec as u64)
}

#[cfg(test)]
mod tests {
    use super::thread_cpu_nanos;
    use std::time::{Duration, Instant};

    /// The property the metric exists for: blocked time is **not** CPU time.
    ///
    /// This is the assertion whose absence let a wall clock be labelled CPU time for
    /// a release line.  A sleeping thread consumes wall time and no CPU, so the two
    /// readings must diverge here -- if this ever fails, every width the batch
    /// reports is meaningless again.
    #[test]
    fn sleeping_threads_do_not_consume_cpu_time() {
        let cpu0 = thread_cpu_nanos();
        let wall0 = Instant::now();
        std::thread::sleep(Duration::from_millis(50));
        let wall = wall0.elapsed();
        let cpu = thread_cpu_nanos().saturating_sub(cpu0);

        assert!(wall >= Duration::from_millis(45), "slept only {:?}", wall);
        assert!(
            cpu < 10_000_000,
            "50 ms asleep was charged {} ns of thread CPU: this is wall time, not \
             CPU time, and every ratio built on it is wrong",
            cpu
        );
    }

    /// The other half: a running thread's CPU time does advance.
    ///
    /// Without this, the test above would pass for a function that returned a
    /// constant.
    #[test]
    fn running_threads_consume_cpu_time() {
        let cpu0 = thread_cpu_nanos();
        let wall0 = Instant::now();
        let mut spins: u64 = 0;
        while wall0.elapsed() < Duration::from_millis(20) {
            spins = spins.wrapping_add(1);
            std::hint::black_box(spins);
        }
        let cpu = thread_cpu_nanos().saturating_sub(cpu0);
        let wall = wall0.elapsed();

        assert!(spins > 0, "the busy loop never ran");
        assert!(
            cpu >= 5_000_000,
            "20 ms of spinning was charged only {} ns of thread CPU",
            cpu
        );
        // and it cannot exceed the wall time it was measured over, by more than the
        // clock's own resolution
        assert!(
            cpu <= wall.as_nanos() as u64 + 5_000_000,
            "thread CPU {} ns exceeds the {} ns of wall it ran in",
            cpu,
            wall.as_nanos()
        );
    }
}
