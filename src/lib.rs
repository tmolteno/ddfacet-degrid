//! DDFacet's BDA degridding kernel as a plain Rust library (DDFacet#191).
//!
//! This repository (`tmolteno/ddfacet-degrid`) is its home since 2026-12-09; it was
//! imported from `tmolteno/DDFacet`'s `rust/ddfacet-degrid` at the v0.16.30 release.
//!
//! The kernel reads model visibilities off a facet grid and subtracts them from the data,
//! one BDA block at a time.  It is its own crate because two extension modules call it:
//! DDFacet's `_ddfacet_gridder`, and killMS's `killMS._native`, which runs the per-facet loop
//! of its Image sky model predict.  killMS used to reach it through C-ABI tables handed over
//! as `PyCapsule`s, with the call structs mirrored by hand in both repositories and a new
//! table for every degrid feature.  As a crate, a new degrid option changes one signature and
//! the compiler checks both callers.
//!
//! What is here: the kernel ([`degridder`]) and everything it uses -- the Jones machinery,
//! the Stokes conversions, the BDA block map and the decorrelation -- because DDFacet's
//! *gridding* kernel uses those too, and `ddfacet-gridder` takes them from here.
//!
//! What is not: anything that touches Python or the process.  No pyo3, numpy, libc or
//! casacure, and no global state, so the kernel is the same in any thread and in either
//! module.  The row locks several DDFacet workers take when they subtract into one shared
//! `vis` are DDFacet's, not the kernel's: [`degridder`] never locks, and
//! [`degridder_row_locked`] takes the locks from its caller ([`RowLocker`]).

pub mod blockmap;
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
