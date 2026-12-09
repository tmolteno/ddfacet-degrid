//! The Python-free core of DDFacet and killMS's gridding (DDFacet#191).
//!
//! This repository (`tmolteno/ddfacet-degrid`) is its home since 2026-12-09; it was
//! imported from `tmolteno/DDFacet`'s `rust/ddfacet-degrid` at the v0.16.30 release, and
//! in the same cycle the whole Python-free core of DDFacet's `ddfacet-gridder` extension
//! moved here with its unit tests: the gridding kernel and its helpers, the row
//! semaphores, the SSD deconvolution lanes, the MS io lanes, the facet stitching and the
//! batched FFT.  What stayed in DDFacet is the pyo3 layer alone -- the `#[pyfunction]`s,
//! the `#[pyclass]` wrappers and the numpy conversion glue.
//!
//! The kernel reads model visibilities off a facet grid and subtracts them from the data,
//! one BDA block at a time.  It is its own crate because two extension modules call it:
//! DDFacet's `_ddfacet_gridder`, and killMS's `killMS._native`, which runs the per-facet loop
//! of its Image sky model predict.  killMS used to reach it through C-ABI tables handed over
//! as `PyCapsule`s, with the call structs mirrored by hand in both repositories and a new
//! table for every degrid feature.  As a crate, a new degrid option changes one signature and
//! the compiler checks both callers.
//!
//! The purity contract is scoped, and the scope matters: **the kernel and what it shares**
//! (`degrid`, `jones`, `stokes`, `blockmap`, `corr`) touches no Python, no process and no
//! global state, and their only dependency is `num-complex` -- the kernel is the same in any
//! thread and in either module, and that is what killMS's safety argument rests on.  The
//! wider core (gridding kernel, deconv and io lanes) is free of Python too, but it is a
//! library: it may use libc (the row semaphores), rustfft, casacure, rayon, rand and
//! ndarray.  The row locks several DDFacet workers take when they subtract into one shared
//! `vis` are the caller's, not the kernel's: [`degridder`] never locks, and
//! [`degridder_row_locked`] takes the locks from its caller ([`RowLocker`]).

pub mod blockmap;
pub mod pool;
pub mod arrays;
pub mod beamstack;
pub mod cf;
pub mod conv;
pub mod cpu;
pub mod degrid_rows;
pub mod fft;
pub mod fits_io;
pub mod gridkernel;
pub mod hmp;
pub mod modelfft;
pub mod msflags;
pub mod msio;
pub mod packed_w;
pub mod sem;
pub mod spectral;
pub mod spectral_fit;
pub mod spi;
pub mod ssd_ga;
pub mod stitch;
pub mod uvindex;
#[cfg(test)]
mod degrid_scaling;

pub mod corr;
pub mod degrid;
pub mod jones;
pub mod stokes;
#[cfg(any(test, feature = "testutil"))]
pub mod testutil;

pub use blockmap::{Block, BlockMap};
pub use corr::{block_mean_freq, CorrectionCalculator, Decorrelation, LSmearing};
pub use degrid::{degridder, degridder_row_locked, BasisWeights, DegridArgs, RowLocker, VisOut};
pub use jones::{give_jones, JonesParams, JonesServer, JonesSet, Mat2};
pub use stokes::{degrid_convert, degrid_layout, CorrFormat, OutStokes};

/// The DDFacet release this kernel is from.  The same string as DDFacet's package version:
/// killMS refuses its native model kernel when the two differ, rather than predict with a
/// kernel that is not the one its DDFacet shipped.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
