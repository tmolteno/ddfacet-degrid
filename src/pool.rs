//! The gridding thread pool, cached per (requested size, process) (DDFacet#153).
//!
//! Moved from ddfacet-gridder's `batch` when the pure cores came to this crate: the
//! facet-stitching kernels (`stitch`) and the batched entries share it.  A request for
//! `n` threads returns the one leaked `rayon::ThreadPool` for `(pid, n)` -- two live
//! generations rather than something the stack shows.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

static POOLS: OnceLock<Mutex<HashMap<(u32, usize), &'static rayon::ThreadPool>>> =
    OnceLock::new();

/// The pool for `nthreads` (0 = rayon's default), leaked and cached per (pid, nthreads).
pub fn pool(nthreads: usize) -> &'static rayon::ThreadPool {
    let n = if nthreads == 0 {
        rayon::current_num_threads()
    } else {
        nthreads
    };
    let key = (std::process::id(), n);
    let pools = POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = pools.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(p) = map.get(&key) {
        return p;
    }
    let p: &'static rayon::ThreadPool = Box::leak(Box::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("ddfacet-grid-{}", i))
            .build()
            .expect("building the gridding thread pool"),
    ));
    map.insert(key, p);
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pool is cached per (requested size, process): re-requesting a size
    /// must hand back the SAME leaked pool (the one the worker-core crash
    /// analysis identified as never-droppable), and a different size a distinct
    /// one.  `0` resolves to rayon's own default and is its own key.
    #[test]
    fn the_pool_is_cached_per_size_and_process() {
        let a = pool(2);
        let b = pool(2);
        assert!(std::ptr::eq(a, b), "a second request for 2 threads must reuse the pool");
        let c = pool(3);
        assert!(!std::ptr::eq(a, c), "3 threads must not share 2-thread's pool");
        let d = pool(0);
        assert_eq!(d.current_num_threads(), rayon::current_num_threads(),
                   "0 threads must mean rayon's default size");
    }
}
