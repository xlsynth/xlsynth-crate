// SPDX-License-Identifier: Apache-2.0

//! Exercise repeated calls through both typed and prepacked function inputs.

use xlsynth_pir::IrValue;
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir_compiler::{CompiledFunction, CompilerError, ExecutionOptions, ExecutionResult};

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

fn compile(ir: &str) -> Result<CompiledFunction> {
    let package = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    Ok(CompiledFunction::compile_package(&package)?)
}

#[test]
fn repeated_calls_reuse_input_and_result_storage() -> Result {
    let jit = compile(
        r#"package arithmetic
top fn sum(x: bits[8] id=1, y: bits[8] id=2) -> bits[8] {
  ret z: bits[8] = add(x, y, id=3)
}"#,
    )?;
    let mut call = jit.new_continuation();
    assert!(call.result().is_err());
    call.set_input(0, &IrValue::make_ubits(8, 3)?)?;
    call.run()?;
    let output = call.result_buffer()?.as_ptr();
    assert_eq!(call.result_buffer()?, [3]);
    let input = call.input_buffer_mut(1)?.as_ptr();
    for y in [7u8, 42, 255] {
        let bytes = call.input_buffer_mut(1)?;
        assert_eq!(bytes.as_ptr(), input);
        bytes[0] = y;
        assert!(call.result_buffer().is_err());
        call.run()?;
        assert_eq!(call.result_buffer()?.as_ptr(), output);
        assert_eq!(call.result_buffer()?, [3u8.wrapping_add(y)]);
    }
    Ok(())
}

#[test]
fn nested_results_reuse_a_separate_buffer_and_preserve_the_input() -> Result {
    let jit = compile(
        r#"package nested
top fn swap(pair: (bits[65], bits[8][2]) id=1) -> (bits[8][2], bits[65]) {
  wide: bits[65] = tuple_index(pair, index=0, id=2)
  bytes: bits[8][2] = tuple_index(pair, index=1, id=3)
  ret swapped: (bits[8][2], bits[65]) = tuple(bytes, wide, id=4)
}"#,
    )?;
    let mut call = jit.new_continuation();
    let wide = IrValue::parse_typed("bits[65]:0x1_0000_0000_0000_0003")?;
    let bytes = IrValue::parse_typed("[bits[8]:11, bits[8]:22]")?;
    call.set_input(0, &IrValue::make_tuple(&[wide.clone(), bytes.clone()]))?;
    let input = call.input_buffer_mut(0)?.as_ptr();
    call.run()?;
    let output = call.result_buffer()?.as_ptr();
    assert_ne!(input, output);
    let expected = IrValue::make_tuple(&[bytes, wide]);
    assert_eq!(call.result()?, expected);
    call.run()?;
    assert_eq!(call.result_buffer()?.as_ptr(), output);
    assert_eq!(call.result()?, expected);
    Ok(())
}

#[test]
fn invalid_typed_and_prepacked_arguments_can_be_corrected() -> Result {
    let jit = compile(
        r#"package narrow
top fn f(x: bits[3] id=1) -> bits[3] {
  ret y: bits[3] = not(x, id=2)
}"#,
    )?;
    let mut call = jit.new_continuation();
    assert!(matches!(
        call.set_input(1, &IrValue::make_ubits(3, 1)?),
        Err(CompilerError::InvalidArgument(_))
    ));
    assert!(matches!(
        call.set_input(0, &IrValue::make_ubits(8, 1)?),
        Err(CompilerError::InvalidArgument(_))
    ));
    assert!(matches!(
        call.input_buffer_mut(1),
        Err(CompilerError::InvalidArgument(_))
    ));
    // A native byte has five unused high bits for a three-bit input.
    call.input_buffer_mut(0)?[0] = 8;
    assert!(matches!(call.run(), Err(CompilerError::InvalidArgument(_))));
    assert!(call.run().is_err());
    assert!(call.result_buffer().is_err());
    call.input_buffer_mut(0)?[0] = 1;
    call.run()?;
    assert_eq!(call.result_buffer()?, [6]);
    call.input_buffer_mut(0)?[0] = 8;
    assert!(call.run().is_err());
    call.set_input(0, &IrValue::make_ubits(3, 3)?)?;
    assert!(call.result().is_err());
    call.run()?;
    assert_eq!(call.result_buffer()?, [4]);
    Ok(())
}

#[test]
fn event_collection_is_per_call_and_per_continuation() -> Result {
    let jit = compile(
        r#"package events
top fn observe(active: bits[1] id=1) -> bits[1] {
  cv: () = cover(active, label="hit", id=2)
  t: token = after_all(id=3)
  check: token = assert(t, active, message="inactive", label="active", id=6)
  tr: token = trace(check, active, format="active={}", data_operands=[active], verbosity=0, id=4)
  ret result: bits[1] = identity(active, id=5)
}"#,
    )?;
    let mut observed = jit.new_continuation_with_options(ExecutionOptions::collect_all());
    let mut quiet = jit.new_continuation_with_options(ExecutionOptions::NO_EVENTS);
    observed.set_input(0, &IrValue::bool(true))?;
    // Disabling optional events must still report failures and clear them
    // on the next invocation.
    assert_eq!(quiet.run()?.assertion_failures.len(), 1);
    quiet.set_input(0, &IrValue::bool(true))?;
    let first = observed.run()?;
    assert_eq!(first.cover_counts[0].count, 1);
    assert_eq!(first.trace_messages.len(), 1);
    assert_eq!(quiet.run()?, ExecutionResult::default());
    observed.set_input(0, &IrValue::bool(false))?;
    let second = observed.run()?;
    assert_eq!(second.cover_counts[0].count, 0);
    assert!(second.trace_messages.is_empty());
    assert_eq!(second.assertion_failures.len(), 1);
    assert_eq!(observed.result()?, IrValue::bool(false));
    assert_eq!(quiet.result()?, IrValue::bool(true));
    Ok(())
}

#[test]
fn native_edits_check_each_field_and_ignore_tuple_padding() -> Result {
    let jit = compile(
        r#"package packing
top fn f(x: (bits[3][2], bits[65]) id=1) -> (bits[3][2], bits[65]) {
  ret y: (bits[3][2], bits[65]) = identity(x, id=2)
}"#,
    )?;
    let mut call = jit.new_continuation();
    call.run()?;
    assert_eq!(call.result_buffer()?, [0; 24]);
    let input = call.input_buffer_mut(0)?;
    input[1] = 8;
    input[2..8].fill(0xff);
    input[16..].copy_from_slice(&2u64.to_ne_bytes());
    assert!(call.run().is_err());
    call.input_buffer_mut(0)?[1] = 7;
    assert!(call.run().is_err());
    call.input_buffer_mut(0)?[16..].copy_from_slice(&1u64.to_ne_bytes());
    call.run()?;
    assert_eq!(
        call.result()?,
        IrValue::parse_typed("([bits[3]:0, bits[3]:7], bits[65]:0x1_0000_0000_0000_0000)")?
    );
    Ok(())
}

#[test]
fn zero_sized_inputs_and_results_need_no_backing_bytes() -> Result {
    let jit = compile(
        r#"package empty
top fn f() -> () {
  ret out: () = tuple(id=1)
}"#,
    )?;
    let mut call = jit.new_continuation();
    assert!(call.input_buffer_mut(0).is_err());
    call.run()?;
    assert!(call.result_buffer()?.is_empty());
    assert_eq!(call.result()?, IrValue::make_tuple(&[]));

    let jit = compile(
        r#"package tokens
top fn observe(x: token id=1) -> token {
  ret result: token = after_all(x, id=2)
}"#,
    )?;
    let mut call = jit.new_continuation();
    assert!(call.input_buffer_mut(0)?.is_empty());
    call.run()?;
    assert_eq!(call.result()?, IrValue::make_token());
    Ok(())
}
