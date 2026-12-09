# ddfacet-degrid

A rust common library for DDFacet and killMS gridding: the **whole Python-free core** of
DDFacet's native backend -- the BDA degridding kernel, the gridding kernel, the Jones,
Stokes and block-map helpers they share, the row semaphores, the SSD deconvolution lanes,
the MS io lanes, the facet stitching and the batched FFT -- with its unit tests.

Pure Rust: no pyo3 and no numpy anywhere in this crate.  The **kernel and what it shares**
(`degrid`, `jones`, `stokes`, `blockmap`, `corr`) is stricter still — its only dependency
is `num-complex`, and no libc, casacure or global state — so it is the same in any thread
and in either extension module that calls it.  The wider core is a library and may use
libc (semaphores), rustfft, casacure, rayon, rand and ndarray.  DDFacet's
`ddfacet-gridder` keeps the pyo3 layer (the `#[pyfunction]`s and `#[pyclass]` wrappers) and
calls in here.

## Who calls it

* **DDFacet's `_ddfacet_gridder`** (the pyo3 module in `tmolteno/DDFacet`, `rust/ddfacet-gridder`):
  the whole Python-free core is this crate's; the extension keeps the `#[pyfunction]`s, the
  `#[pyclass]` wrappers and the numpy conversion glue.  Its degrid entry adds the row
  semaphores DDFacet's workers need when they subtract into one shared `vis`.
* **killMS's `killMS._native`**: the per-facet loop of its Image sky model predict.  It pins the
  crate exactly (`ddfacet-degrid = "=X.Y.Z"`) and compares the version it linked
  (`killMS._native.degridKernelVersion`) with the version of the DDFacet it runs on; on a
  mismatch it falls back to its Python facet loop.

Both used to reach the kernel through C-ABI tables handed over as `PyCapsule`s, with the call
structs mirrored by hand.  As a crate, a new degrid option is one signature the compiler checks
at both callers.

## Provenance

Imported from `tmolteno/DDFacet` (private), `rust/ddfacet-degrid`, at the v0.16.30 release
commit `c892be82`, on 2026-12-09.  In the same cycle the Python-free core of DDFacet's
`ddfacet-gridder` moved here with its 172 unit tests (228 run here in all); this
repository is the source of truth since, and DDFacet and killMS consume the crate from
crates.io.  The move is source relocation only: the extension DDFacet builds from it is
bit-identical over the golden harness (39/39 cases at zero tolerance).

## Versioning and releases

**The crate's version tracks DDFacet's release version**, and the crate is published at every
DDFacet release, even when the kernel code did not change: killMS's runtime check is an exact
match against the DDFacet it runs on, so a DDFacet `X.Y.Z` needs a crate `X.Y.Z`.

The release is an annotated tag push, and it publishes to crates.io through **Trusted
Publishing** (GitHub Actions OIDC — no stored API token in this repository):

1. bump `version` in `Cargo.toml` to the upcoming DDFacet version and commit;
2. `cargo test --release` on the machine (the gate; CI is not the test gate here);
3. `git tag -a vX.Y.Z && git push origin main vX.Y.Z` (SSH remote);
4. `.github/workflows/release.yml` checks the tag equals the manifest version, runs
   `cargo test --locked --release` and `cargo package --locked`, then `cargo publish --locked`
   with a short-lived token minted by `rust-lang/crates-io-auth-action`.

The trust is configured per crate on <https://crates.io/crates/ddfacet-degrid/settings>
(Trusted Publishing → GitHub publisher: repository `tmolteno/ddfacet-degrid`, workflow file
`release.yml`).  **Renaming `release.yml` breaks the trust** — update the crates.io entry first.

Consumers pin exactly, e.g. `ddfacet-degrid = "=0.16.30"` in `Cargo.toml`; a version that was
never published fails the build loudly, which is the intended order: publish the crate first,
then release DDFacet, then bump killMS's pin when it wants the new kernel.

## Working on the kernel inside a caller's tree

DDFacet's `rust/Cargo.toml` carries a commented `[patch.crates-io]` override pointing at a
checkout of this repository next to it, so kernel development does not need a publish per step.
The `testutil` cargo feature (kernel test fixtures shared with the gridder's tests) is off in
every published build.

## Licence

GPL-2.0-or-later (the crate's SPDX, matching the source as contributed to DDFacet); the
[LICENSE](LICENSE) file of this repository is the GPLv3 text, which the "or later" grant permits.

## Issues

The issue tracker is **here**, public: <https://github.com/tmolteno/ddfacet-degrid/issues>.
