# Reference Docker image

This directory defines the Linux x86-64 contributor image used for local development
and CI. `VALIDATION_MODE` accepts exactly `full` or `build-only`; `full` is the
default. From the repository root, build the complete reference image with Docker
BuildKit (the default in current Docker):

```shell
docker build --platform linux/amd64 --progress=plain \
  -f docker/Dockerfile -t xlsynth-dev-offline .
```

The default full build includes workspace `cargo check`, nextest tests, doctests,
and pre-commit, all with the container network disabled. Full preparation also
compile-checks the solver-independent `fuzz_gate_fn_roundtrip` target with
sanitizers disabled. Pre-commit does not build benchmarks or fuzz targets;
dedicated CI jobs cover those builds.
Workspace commands enable `with-bitwuzla-system`, using the same pinned Bitwuzla
binaries as CI.

For a faster workspace-build sanity check, select build-only explicitly:

```shell
docker build --build-arg VALIDATION_MODE=build-only \
  --platform linux/amd64 --progress=plain \
  -f docker/Dockerfile -t xlsynth-dev-build-only .
```

Build-only fetches the main Cargo workspace online, then performs a real
network-disabled `cargo build --workspace --frozen --features with-bitwuzla-system`.
It omits pre-commit environment setup and execution, fuzz compilation, nextest,
tests, and doctests. The `container-build-and-test` CI job uses this mode from a
fresh checkout; full mode remains the contributor default.

CI persists only the Dockerfile's `tools` stage through the GitHub Actions
BuildKit cache. The `validation` stage is rebuilt without caching, so each job
still resolves workspace dependencies and runs the network-disabled build.
Neither stage is pushed to a container registry by CI.

Both modes contain the source, resolved main-workspace Cargo lockfile and
dependencies, matching XLS DSO/DSLX standard library, and tool caches. Full mode
also contains fuzz-workspace and pre-commit hook caches. Repeat full checks or open a
shell without mounting host caches or source:

```shell
docker run --rm --network=none xlsynth-dev-offline bash docker/check_offline.sh
docker run --rm -it --network=none xlsynth-dev-offline
```

A build-only image can rerun its narrower command explicitly:

```shell
docker run --rm --network=none \
  xlsynth-dev-build-only bash docker/check_offline.sh --mode build-only
```

The Dockerfile has two online preparation phases. `install_tools.sh` installs the
system packages, Rust toolchain, Cargo extensions, and solver DSOs in a reusable
layer. `prepare_workspace.sh` resolves the repository-specific XLS artifacts and
Cargo dependencies, then writes `~/.xlsynth_container_env.sh` for the offline check
and interactive shells. Full mode additionally prepares pre-commit environments and
fuzz workspaces.

Inside the shell, use the same explicit solver feature:

```shell
cargo check --workspace --features with-bitwuzla-system --frozen
cargo test --workspace --features with-bitwuzla-system --frozen
```

Bitwuzla is an opt-in Cargo feature, but the default optimization and proof paths
require it. An unfeatured `cargo check` can succeed while an unfeatured workspace
`cargo test` fails on those paths; installing the DSO alone does not enable the
Rust feature. The separate CI solver matrix covers other solver configurations.

`CARGO_NET_OFFLINE=true` skips the crates.io version-comparison
tests, which check live publication state rather than build correctness. Other
workspace tests, including the local version-consistency checks, still run.

The bare Ubuntu image uses APT's built-in retries to install Python. The Python
helper can then switch Ubuntu mirrors if downloads stall while installing the
remaining tools. Each index or package download attempt has a five-minute limit. On a slow
connection, pass `--build-arg CI_APT_DOWNLOAD_TIMEOUT_SECONDS=600` to allow ten
minutes or use `0` to disable the limit. The timer stops before package installation.

Compilation defaults to four jobs with incremental compilation and debug info
disabled to reduce memory and disk use. Override compilation/test concurrency with
`--build-arg BUILD_JOBS=2` on a smaller machine. On ARM hosts, the x86-64 image requires
Docker's emulation support; the release binaries used here are not Linux ARM builds.

## Preparation and reproducibility

The image pins Ubuntu by digest, Rust by nightly date, cargo-nextest/cargo-fuzz by
version, and the Linux Slang binary by GitHub asset ID plus a checked-in SHA-256.
Full online preparation fetches all Cargo workspaces used by hooks before any
offline hook runs; build-only fetches only the main workspace needed for its
offline compilation. XLS artifacts are resolved using
`scripts/get_required_libxls_dso_and_tools_release_tag.py`, stored under a
release/platform-specific directory, and supplied through `XLS_DSO_PATH`,
`DSLX_STDLIB_PATH`, and `LD_LIBRARY_PATH`. No globally installed XLS DSO is needed.

The Slang pin lives in `scripts/slang_rocky8.sha256`. The downloader fetches asset
ID `220397578` from
`https://api.github.com/repos/xlsynth/slang-rs/releases/assets/220397578` with
GitHub's binary-asset `Accept` header and rejects any payload whose complete-file
hash differs. To update it, choose the intended asset ID, download that exact
asset without credentials, verify the resulting ELF and SHA-256, then update the
caller URL and digest together. The current digest,
`7f6dbe2d7b8d86adf982675eea428397a22467a3ead7590b5de95b6e3a63aa36`, was
bootstrapped on 2026-08-27 by matching an unauthenticated asset download against
`/usr/local/bin/slang` from the already validated `ea1f97d3` image
`cec8471522de8839bcb78c9a1a1c252767b18515a98c844489ca203d5ddd2433`. This
freezes an existing trusted input; it is not independent source/build provenance,
and deleting the upstream asset can still make the pin unavailable.

Artifact downloads honor `Retry-After` (seconds or an HTTP date) and
`X-RateLimit-Reset` when the API quota is exhausted. Other failures use
exponential backoff with jitter; recognized rate limits without usable retry
headers start with a one-minute delay. The shared downloader limits total retry
sleep to 300 seconds by default, configurable with `--max-retry-wait-seconds`.
This budget excludes request timeouts. If a server requires more time than the
remaining budget allows, the download fails with the required wait in its error
instead of retrying before the server permits it. `--attempts` still bounds the
number of attempts, and the final failure does not sleep.

`.dockerignore` excludes host Git metadata, build outputs, Cargo lockfiles, and
downloaded artifacts. The image creates a local Git index solely for pre-commit,
so linked worktrees work too and host Git credentials are not copied.

The offline checks are hermetic with respect to networking, and `--frozen` preserves
the Cargo resolution captured during preparation. Rebuilding an image from the
same commit is **not yet bit-for-bit reproducible**: this repository does not commit
Cargo lockfiles, and apt/Python package repositories can change. The pinned Slang
asset fails closed on content changes, but its upstream availability is not
guaranteed. To reproduce a particular prepared environment, retain and reuse that
image by image ID/digest (or save it with `docker save`), rather than rebuilding
from live package sources. The Cargo lockfiles remain in the image for inspection.
