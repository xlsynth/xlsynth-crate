# SPDX-License-Identifier: Apache-2.0

# Pin the Linux x86-64 C toolchain, linker and system libraries.
FROM buildpack-deps:bookworm@sha256:b765161432055d7be460cd148fd0b04e2ccafde49235e0e81bf95abc08295f1b AS tools
ENV PATH=/opt/rust/bin:/opt/protoc/bin:${PATH} \
    PROTOC=/opt/protoc/bin/protoc \
    CARGO_HOME=/opt/cargo \
    CARGO_PROFILE_DEV_DEBUG=0 \
    XLS_DSO_PATH=/opt/xls/libxls.so \
    DSLX_STDLIB_PATH=/opt/xls/xls/dslx/stdlib \
    LD_LIBRARY_PATH=/opt/xls
WORKDIR /src
COPY scripts/bx_contract/fetch.sh scripts/bx_contract/
COPY scripts/get_required_libxls_dso_and_tools_release_tag.py scripts/protoc-29.1-linux-x86_64.zip.sha256 scripts/
COPY xlsynth-sys/build.rs xlsynth-sys/
RUN --mount=type=secret,id=ca_bundle,target=/etc/ssl/certs/ca-certificates.crt \
    bash scripts/bx_contract/fetch.sh driver

# Downstream checks can build the same driver with their own Lean distribution.
FROM tools AS driver-deps
COPY . .
# cargo fetch writes the lockfile used by offline builds in this image.
RUN --mount=type=secret,id=ca_bundle,target=/etc/ssl/certs/ca-certificates.crt \
    cargo fetch --target x86_64-unknown-linux-gnu
ENV CARGO_NET_OFFLINE=true

FROM driver-deps AS proof-deps
ENV XLSYNTH_LEAN=/opt/lean/bin/lean
RUN --mount=type=secret,id=ca_bundle,target=/etc/ssl/certs/ca-certificates.crt \
    bash scripts/bx_contract/fetch.sh lean
CMD ["cargo", "test", "--frozen", "-p", "xlsynth-driver", "--test", "bx_contract", "--", "--include-ignored"]
