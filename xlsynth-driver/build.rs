// SPDX-License-Identifier: Apache-2.0

fn main() {
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let schema = "proto/block_transforms.proto";
    prost_build::Config::new()
        .protoc_arg("--experimental_allow_proto3_optional")
        .enable_type_names()
        .file_descriptor_set_path(out.join("block_transforms.bin"))
        .compile_protos(&[schema], &["proto"])
        .expect("compile block transformation schema");
    println!("cargo:rerun-if-changed={schema}");
}
