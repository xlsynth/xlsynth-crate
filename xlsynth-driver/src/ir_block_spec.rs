// SPDX-License-Identifier: Apache-2.0

//! Shared input and scoped target decoding for block transformations.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::{Arg, Command, value_parser};
use prost_reflect::{DescriptorPool, DynamicMessage};
use xlsynth_pir::instance_path::{BlockReference, ScopedInstancePath};
use xlsynth_pir::ir::Package;
use xlsynth_pir::ir_parser::Parser;

use crate::common::ir_output_args;

include!(concat!(env!("OUT_DIR"), "/block_specs.rs"));

/// Both commands select a block from a PIR package and emit IR.
pub fn command(name: &'static str) -> Command {
    Command::new(name)
        .args(ir_output_args())
        .arg(
            Arg::new("input")
                .value_name("BLOCK_IR")
                .value_parser(value_parser!(PathBuf))
                .required(true)
                .help("PIR package with named block instantiations"),
        )
        .arg(
            Arg::new("top")
                .long("top")
                .value_name("BLOCK")
                .help("Override the package top or select a block in an unmarked package"),
        )
}

pub fn read_package(input: &Path) -> Result<Package> {
    let ir = fs::read_to_string(input).with_context(|| format!("reading '{}'", input.display()))?;
    Parser::new(&ir)
        .parse_and_verify_package()
        .with_context(|| format!("parsing block IR from '{}'", input.display()))
}

/// Decode text and binary specs using the same generated schema.
pub fn read_config<T: prost::Name + Default>(path: &Path) -> Result<T> {
    let contents = fs::read(path).with_context(|| format!("reading '{}'", path.display()))?;
    if matches!(
        path.extension().and_then(|ext| ext.to_str()),
        Some("pb" | "proto")
    ) {
        return Ok(T::decode(contents.as_slice())?);
    }
    let pool = DescriptorPool::decode(
        include_bytes!(concat!(env!("OUT_DIR"), "/block_specs.bin")).as_slice(),
    )?;
    let descriptor = pool
        .get_message_by_name(&T::full_name())
        .with_context(|| format!("missing descriptor for {}", T::full_name()))?;
    Ok(
        DynamicMessage::parse_text_format(descriptor, std::str::from_utf8(&contents)?)?
            .transcode_to()?,
    )
}

/// Preserve the difference between an omitted scope and a malformed scope.
pub fn targets(paths: Vec<xlsynth::instance::ScopedInstancePath>) -> Vec<ScopedInstancePath> {
    paths
        .into_iter()
        .map(|target| ScopedInstancePath {
            scope: target.scope.map(|block| BlockReference {
                source_file: block.source_file,
                block_name: block.block_name,
            }),
            path: target.path,
        })
        .collect()
}
