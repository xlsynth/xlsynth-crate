// SPDX-License-Identifier: Apache-2.0

//! Check BX method dispatch and visibility across module boundaries.

use std::{error::Error, fs};
use tempfile::tempdir;
use xlsynth_bx::{ImportOptions, check_source_with_options};
use xlsynth_pir::random_inputs::generate_argument_sets_from_seed;

use crate::eval::expr_eval::{BlockEvaluator, bx_source, compile_bundled_dslx};
use crate::input_seed;

/// Specialize the same imported caller on two distinct Packet types. Their
/// results are complements so confusing the types is visible even at width 1.
pub fn check_imported_struct_methods(data: &[u8]) -> Result<(), Box<dyn Error>> {
    let [flags, width, op] = std::array::from_fn(|i| data.get(i).copied().unwrap_or(0));
    let sign = if flags & 1 == 0 { 'u' } else { 's' };
    let word = format!("{sign}N[{}]", width % 96 + 1);
    let op = ["+", "-", "^", "|"][usize::from(op % 4)];
    let strict = if flags & 2 == 0 {
        ""
    } else {
        "#![require_define_before_use]"
    };
    let packet = |invert: &str| {
        format!(
            r#"
pub struct Packet {{ x: {word} }}
pub type Input = Packet;
impl Packet {{
    fn mix(self, n: {word}) -> {word} {{ {invert}(self.x {op} n) }}
    pub fn step(self, n: {word}) -> Self {{ Self {{ x: self.mix(n) }} }}
    pub fn get(self) -> {word} {{ self.x }}
}}
"#
        )
    };
    let dir = tempdir()?;
    let options = ImportOptions {
        additional_search_paths: vec![dir.path()],
        ..Default::default()
    };
    let mut imports = vec!["use client;"];
    let (left_import, left_type) = match (flags >> 2) & 3 {
        0 => (None, "Packet"),
        1 => (Some("use left::Packet;"), "Packet"),
        2 => (Some("use left;"), "left::Packet"),
        _ => (Some("use left::Input;"), "Input"),
    };
    let (local, left_owner) = if let Some(import) = left_import {
        fs::write(dir.path().join("left.bx"), packet(""))?;
        imports.push(import);
        (String::new(), "left")
    } else {
        (packet(""), "<root>")
    };
    fs::write(dir.path().join("right.bx"), packet("!"))?;
    let right_type = if flags & 16 == 0 {
        imports.push("use right;");
        "right::Packet"
    } else {
        fs::write(
            dir.path().join("bridge.bx"),
            "use right; pub type Input = right::Packet;",
        )?;
        imports.push("use bridge;");
        "bridge::Input"
    };

    let (kind, clock) = if flags & 32 == 0 {
        ("fn", "")
    } else {
        ("block", "clk, ")
    };
    let client = |expr: &str| {
        format!("{strict}\npub {kind} apply<T>({clock}p: T, n: {word}) -> {word} {{ {expr} }}")
    };
    // Vary which specialization is checked first, independently of import
    // order. The result tuple always lists the left packet first.
    let left_call = "let lhs = client::apply(a, n);";
    let right_call = "let rhs = client::apply(b, n);";
    let (first, second, first_owner) = if flags & 64 == 0 {
        (left_call, right_call, left_owner)
    } else {
        (right_call, left_call, "right")
    };
    let params = format!("x: {word}, n: {word}");
    let result = format!("({word}, {word}, {word}, {word})");
    let body = format!(
        r#"let a = {left_type} {{ x }};
let b = {right_type} {{ x }};
{first}
{second}
(lhs, rhs, a.step(n).get(), b.step(n).get())"#
    );
    let block = bx_source(&params, &result, &body);
    let reference = compile_bundled_dslx(
        &params,
        &result,
        &format!("let y = x {op} n; (y, !y, y, !y)"),
    )?;
    let client_path = dir.path().join("client.bx");
    fs::write(&client_path, client("p.step(n).get()"))?;
    let root = |imports: &[&str]| format!("{strict}\n{}\n{local}\n{block}", imports.join("\n"));
    let forward = root(&imports);
    imports.reverse();
    let sources = [forward, root(&imports)];
    for source in &sources {
        let checked = check_source_with_options(source, &options)?;
        let bx = BlockEvaluator::lower(&checked, source)?;
        for args in generate_argument_sets_from_seed(&bx.function, input_seed(data), 4) {
            bx.compare_ir(&reference, &args)?;
        }
    }

    // The same private helper is legal inside Packet.step. Specializing
    // client::apply must not grant the client the receiver's visibility.
    fs::write(client_path, client("p.mix(n)"))?;
    let expected = format!("method 'mix' is private to module '{first_owner}'");
    for source in &sources {
        let Err(error) = check_source_with_options(source, &options) else {
            return Err(format!("client::apply called a private method\n{source}").into());
        };
        if !error.contains(&expected) {
            return Err(format!("expected {expected}, got {error}\n{source}").into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::check_imported_struct_methods;
    use std::error::Error;

    #[test]
    fn imported_struct_methods_preserve_identity_and_privacy() -> Result<(), Box<dyn Error>> {
        for flags in 0..128 {
            for (width, op) in [(0, 0), (95, 2)] {
                check_imported_struct_methods(&[flags, width, op])?;
            }
        }
        Ok(())
    }
}
