// SPDX-License-Identifier: Apache-2.0

fn main() {
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let schemas = [
        "proto/scoped_instance_path.proto",
        "proto/hoist.proto",
        "proto/replacement.proto",
    ];
    prost_build::Config::new()
        .protoc_arg("--experimental_allow_proto3_optional")
        .enable_type_names()
        .include_file("block_specs.rs")
        .file_descriptor_set_path(out.join("block_specs.bin"))
        .compile_protos(&schemas, &["proto"])
        .expect("compile block transformation schemas");
    for schema in schemas {
        println!("cargo:rerun-if-changed={schema}");
    }
}
