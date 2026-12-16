// SPDX-License-Identifier: Apache-2.0

fn main() {
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    prost_build::Config::new()
        .protoc_arg("--experimental_allow_proto3_optional")
        .file_descriptor_set_path(out.join("hoist.bin"))
        .compile_protos(&["proto/hoist.proto"], &["proto"])
        .expect("compile the ir-hoist configuration schema");
    println!("cargo:rerun-if-changed=proto/hoist.proto");
}
