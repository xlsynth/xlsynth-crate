# Check the BX interface and proofs offline

Run the same check as the `BX contracts` workflow from a clean checkout on
Linux x86-64 with Docker and BuildKit. Record `git rev-parse HEAD` when sharing
a result. The driver comes from that checkout.

```sh
docker build -f scripts/bx_contract/Dockerfile -t bx-contract .
docker run --rm --network=none bx-contract
```

The build downloads and checks the inputs. The container then compiles the
driver with Cargo's frozen dependency graph, generates an interface from a
declaration alone and runs Lean on a use of its named fields. It checks
both [delay implementations](../../xlsynth-lean/examples/block_contract)
and extracts each child model again from the returned IR. A wrong helper,
incompatible reset, or invalid proof must fail without emitting IR.
Each invocation starts with an empty build directory. Missing tools fail
the check. See the [proof scope](../../xlsynth-lean/README.md#check-a-bx-extern-block-against-a-lean-specification)
before relying on a result.

The Dockerfile pins the system libraries and C tools by image digest.
`fetch.sh` checks the Rust nightly (2026-12-03), protoc 29.1, XLS 0.65.2
library and DSLX standard library, and Lean 4.34.1 including its libraries.
The `driver-deps` build stage stops before installing Lean. In that image,
`cargo build --frozen -p xlsynth-driver` writes `target/debug/xlsynth-driver`
and links against `/opt/xls/libxls.so`.

During the image build, `cargo fetch` selects compatible Rust dependencies
and writes `/src/Cargo.lock`. The offline check uses those exact versions.
A fresh image can select different versions for the same source revision.
To repeat a check with the same dependencies, reuse the image.
