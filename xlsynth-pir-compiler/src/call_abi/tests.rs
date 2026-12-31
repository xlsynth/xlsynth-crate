// SPDX-License-Identifier: Apache-2.0

//! Exercise retained call boundaries directly, independently of JIT inlining.

use cranelift_codegen::ir::{AbiParam, types};
use xlsynth_pir::IrValue;
use xlsynth_pir::ir::Package;
use xlsynth_pir::ir_eval::{FnEvalResult, eval_fn_in_package};
use xlsynth_pir::ir_parser::Parser;

use super::{
    ArgumentId, BufferRequirements, CallAbi, FunctionCallAbi, InputBuffer, InputLocation,
    InputSource, NativeArgument, OutputDestination, OutputLocation,
};
use crate::{
    Body, CompiledFunction, CompilerError, ExecutionOptions, NodeSchedule, capture_prepared_clif,
    compile_package_aot, plan_reachable_functions,
};

/// Skip call-site optimizations while using the normal signature and scratch
/// plans.
fn compile_retained(package: &Package) -> Result<CompiledFunction, CompilerError> {
    let entry = package
        .get_top_fn()
        .expect("test package has a top function");
    CompiledFunction::compile_prepared(package, entry, NodeSchedule::PressureAware)
}

#[test]
fn nested_native_invokes_need_no_call_scratch() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package test

fn mix(seed: bits[5] id=1, data: bits[65] id=2, key: bits[64] id=3) -> bits[5] {
  hi: bits[5] = bit_slice(data, start=60, width=5, id=4)
  salt: bits[5] = bit_slice(key, start=59, width=5, id=5)
  sum: bits[5] = add(seed, hi, id=6)
  ret result: bits[5] = xor(sum, salt, id=7)
}

fn twice(data: bits[65] id=8, key: bits[64] id=9, seed: bits[5] id=10) -> bits[10] {
  first: bits[5] = invoke(seed, data, key, to_apply=mix, id=11)
  second: bits[5] = invoke(first, data, key, to_apply=mix, id=12)
  ret both: bits[10] = concat(first, second, id=13)
}

top fn f(seed: bits[5] id=14, data: bits[65] id=15, key: bits[64] id=16) -> bits[10] {
  ret result: bits[10] = invoke(data, key, seed, to_apply=twice, id=17)
}"#;
    let package = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let plans = plan_reachable_functions(
        Some(&package),
        Body::Function(package.get_top_fn().unwrap()),
        NodeSchedule::PressureAware,
    )?;
    let CallAbi::Function(top) = &plans.plans["f"].abi else {
        panic!("expected function")
    };
    let [
        NativeArgument::InputTable(inputs),
        NativeArgument::OutputBuffer {
            destination: OutputDestination::FunctionResult,
            requirements,
        },
        NativeArgument::Scratch(scratch),
        NativeArgument::Context,
    ] = top.native.arguments.as_slice()
    else {
        panic!("unexpected entry signature")
    };
    assert!(top.native.returns.is_empty());
    assert_eq!(
        *requirements,
        BufferRequirements {
            byte_count: 2,
            alignment: 2
        }
    );
    assert_eq!(scratch.byte_count, 0);
    assert_eq!(top.result, OutputLocation::ByPointer(ArgumentId(1)));
    assert_eq!(inputs.len(), 3);
    for (index, input) in inputs.iter().enumerate() {
        assert_eq!(
            top.parameters[index],
            InputLocation::PointerTableEntry {
                argument: ArgumentId(0),
                index,
            }
        );
        assert_eq!(
            *input,
            InputBuffer::Value {
                source: InputSource::FunctionArgument(index),
                requirements: (&top.layouts.params[index]).into(),
            }
        );
    }
    let CallAbi::Function(mix) = &plans.plans["mix"].abi else {
        panic!("expected internal function")
    };
    assert_eq!(
        mix.parameters,
        [
            InputLocation::ByValue(ArgumentId(0)),
            InputLocation::ByPointer(ArgumentId(1)),
            InputLocation::ByValue(ArgumentId(2)),
        ]
    );
    assert_eq!(mix.result, OutputLocation::NativeReturnValue(0));
    assert_eq!(
        mix.native.returns[0].destination,
        OutputDestination::FunctionResult
    );
    let compiler = compile_retained(&package)?;
    assert_eq!(compiler.scratch_byte_count(), 0);
    for (seed, data, key) in [
        (
            31u8,
            [0xf000_0000_0000_0000u64, 1],
            0x9800_0000_0000_0000u64,
        ),
        (5, [0x2000_0000_0000_0000, 0], u64::MAX),
        (3, [0, 1], 0),
    ] {
        let args = [
            IrValue::make_ubits(5, seed.into())?,
            IrValue::parse_typed(&format!("bits[65]:0x{:x}{:016x}", data[1], data[0]))?,
            IrValue::make_ubits(64, key)?,
        ];
        let FnEvalResult::Success(expected) =
            eval_fn_in_package(&package, package.get_top_fn().unwrap(), &args)
        else {
            panic!("evaluation failed for {args:?}");
        };
        let inputs = [
            std::ptr::from_ref(&seed),
            data.as_ptr().cast(),
            std::ptr::from_ref(&key).cast(),
        ];
        let mut result = 0u16;
        // SAFETY: the public entry takes pointers to a u8, two u64 limbs
        // and a u64. All inputs are aligned and disjoint from the u16 result.
        unsafe { compiler.run_native(&inputs, std::ptr::from_mut(&mut result).cast())? };
        assert_eq!(IrValue::make_ubits(10, result.into())?, expected.value);
    }
    Ok(())
}

#[test]
fn event_context_follows_only_the_invokes_that_need_it() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package test

fn leaf(x: bits[1] id=1) -> bits[1] {
  seen: () = cover(x, label="seen", id=2)
  ret y: bits[1] = identity(x, id=3)
}

fn forward(x: bits[1] id=4) -> bits[1] {
  ret y: bits[1] = invoke(x, to_apply=leaf, id=5)
}

fn invert(x: bits[1] id=6) -> bits[1] {
  ret y: bits[1] = not(x, id=7)
}

top fn f(x: bits[1] id=8) -> bits[1] {
  y: bits[1] = invoke(x, to_apply=forward, id=9)
  ret z: bits[1] = invoke(y, to_apply=invert, id=10)
}"#;
    let package = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let clif = capture_prepared_clif(Some(&package), package.get_top_fn().unwrap())?;
    let context = clif.entry_function().signature.params[3];
    let scalar = AbiParam::new(types::I8);
    let mut params = Vec::new();
    for (&id, f) in &clif.functions {
        if id != clif.entry {
            assert_eq!(f.signature.returns, [scalar]);
            params.push(f.signature.params.clone());
        }
    }
    // Only leaf and forward need a context. No function needs a block base.
    params.sort_by_key(Vec::len);
    assert_eq!(
        params,
        [vec![scalar], vec![scalar, context], vec![scalar, context]]
    );
    let result = compile_retained(&package)?
        .run_ir_values_with_events(&[IrValue::bool(true)], ExecutionOptions::collect_all())?;
    assert_eq!(result.value, IrValue::bool(false));
    assert!(
        matches!(&result.events.cover_counts[..], [hit] if hit.node_text_id == 2 && hit.count == 1)
    );
    Ok(())
}

#[test]
fn callee_and_caller_share_the_same_literal_image() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package test

fn leaf() -> bits[8][3] {
  ret data: bits[8][3] = literal(value=[1, 2, 3], id=1)
}

top fn f(s: bits[1] id=2) -> bits[8][3] {
  a: bits[8][3] = invoke(to_apply=leaf, id=3)
  b: bits[8][3] = literal(value=[1, 2, 3], id=4)
  ret result: bits[8][3] = sel(s, cases=[a, b], id=5)
}"#;
    let package = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let clif = capture_prepared_clif(Some(&package), package.get_top_fn().unwrap())?;
    assert_eq!(clif.functions.len(), 2);
    assert_eq!(clif.literal_data.len(), 1);
    assert_eq!(
        clif.literal_data.values().next().unwrap().as_ref(),
        &[1, 2, 3]
    );
    Ok(())
}

#[test]
fn package_compiler_reuses_static_callee_scratch_across_invoke_sites() {
    let package = Parser::new(
        r#"package test

fn select_first(x: bits[8] id=1) -> bits[8] {
  values: bits[8][32] = array(x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, id=2)
  zero: bits[5] = literal(value=0, id=3)
  ret selected: bits[8] = array_index(values, indices=[zero], id=4)
}

top fn f(x: bits[8] id=5) -> bits[8] {
  first: bits[8] = invoke(x, to_apply=select_first, id=6)
  ret second: bits[8] = invoke(first, to_apply=select_first, id=7)
}
"#,
    ).parse_and_validate_package().unwrap();
    let compiler = compile_retained(&package).unwrap();
    // Both calls share the callee's 32-byte array. Scalar arguments and
    // results travel directly, so neither call site needs its own storage.
    assert_eq!(compiler.scratch_byte_count(), 32);
    assert_eq!(compiler.run_u64(&[42]).expect("execute"), 42);
}

#[test]
fn package_compiler_passes_aggregate_invokes_by_native_address() {
    let ir = r#"package test

fn preserve(values: bits[8][2] id=1) -> bits[8][2] {
  ret result: bits[8][2] = identity(values, id=2)
}

top fn f(values: bits[8][2] id=3) -> bits[8][2] {
  ret result: bits[8][2] = invoke(values, to_apply=preserve, id=4)
}
"#;
    let package = Parser::new(ir)
        .parse_and_validate_package()
        .expect("test PIR package should parse and validate");
    let compiler = compile_retained(&package).expect("package should compile");
    let values = IrValue::parse_typed("[bits[8]:0x12, bits[8]:0xa5]").unwrap();
    let expected = match eval_fn_in_package(
        &package,
        package.get_top_fn().unwrap(),
        std::slice::from_ref(&values),
    ) {
        FnEvalResult::Success(success) => success.value,
        other => panic!("PIR evaluation failed: {other:?}"),
    };
    assert_eq!(
        compiler
            .run_ir_values(std::slice::from_ref(&values))
            .expect("execute aggregate invoke"),
        expected
    );
}

#[test]
fn zero_width_invoke_result_feeds_zero_extension() {
    let package = Parser::new(
        r#"package test

fn pass(x: bits[0] id=1) -> bits[0] {
  ret value: bits[0] = identity(x, id=2)
}

top fn f(x: bits[0] id=3) -> bits[8] {
  empty: bits[0] = invoke(x, to_apply=pass, id=4)
  ret widened: bits[8] = zero_ext(empty, new_bit_count=8, id=5)
}"#,
    )
    .parse_and_validate_package()
    .unwrap();
    let compiler = compile_retained(&package).unwrap();
    assert_eq!(compiler.scratch_byte_count(), 0);
    assert_eq!(compiler.run_u64(&[0]).expect("execute empty invoke"), 0);
}

#[test]
fn map_and_invoke_share_a_void_callee_with_a_direct_caller()
-> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package test

fn negate(x: bits[8] id=1) -> bits[8] {
  ret y: bits[8] = neg(x, id=2)
}

fn call_negate(x: bits[8] id=3) -> bits[8] {
  ret y: bits[8] = invoke(x, to_apply=negate, id=4)
}

top fn f(xs: bits[8][2] id=5, x: bits[8] id=6) -> (bits[8][2], bits[8]) {
  ys: bits[8][2] = map(xs, to_apply=negate, id=7)
  y: bits[8] = invoke(x, to_apply=call_negate, id=8)
  ret both: (bits[8][2], bits[8]) = tuple(ys, y, id=9)
}"#;
    let package = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let top = package.get_top_fn().unwrap();
    let clif = capture_prepared_clif(Some(&package), top)?;
    assert_eq!(clif.functions.len(), 3);
    let pointer = clif.entry_function().signature.params[0];
    let scalar = AbiParam::new(types::I8);
    let mut tables = 0;
    for f in clif.functions.values() {
        if f.signature.params == [pointer; 4] {
            // The public entry and the dual-use map body write buffered
            // results.
            assert!(f.signature.returns.is_empty());
            tables += 1;
        } else {
            // call_negate forwards scratch and context to the map body.
            assert_eq!(f.signature.params, [scalar, pointer, pointer]);
            assert_eq!(f.signature.returns, [scalar]);
        }
    }
    assert_eq!(tables, 2);

    let compiler = compile_retained(&package)?;
    let aot = compile_package_aot(&package, "f", "test_entry")?;
    assert_eq!(aot.param_layouts, compiler.param_layouts());
    assert_eq!(&aot.result_layout, compiler.result_layout());
    assert_eq!(&aot.metadata, compiler.metadata());
    assert_eq!(aot.scratch_byte_count, clif.scratch_bytes);
    assert_eq!(aot.scratch_byte_count, compiler.scratch_byte_count());
    assert_eq!(aot.scratch_alignment, compiler.scratch_alignment());

    let args = [
        IrValue::parse_typed("[bits[8]:1, bits[8]:2]")?,
        IrValue::make_ubits(8, 3)?,
    ];
    let FnEvalResult::Success(expected) = eval_fn_in_package(&package, top, &args) else {
        panic!("evaluation failed");
    };
    drop(package);
    assert_eq!(compiler.run_ir_values(&args)?, expected.value);
    Ok(())
}

#[test]
fn direct_caller_forwards_events_from_map_and_counted_for() -> Result<(), Box<dyn std::error::Error>>
{
    let ir = r#"package test

fn tap(x: bits[1] id=1) -> bits[1] {
  seen: () = cover(x, label="mapped", id=2)
  ret y: bits[1] = identity(x, id=3)
}

fn visit(i: bits[2] id=4, x: bits[1] id=5) -> bits[1] {
  seen: () = cover(x, label="loop", id=6)
  ret y: bits[1] = not(x, id=7)
}

fn driver(x: bits[1] id=8) -> bits[1] {
  data: bits[1][2] = array(x, x, id=9)
  mapped: bits[1][2] = map(data, to_apply=tap, id=10)
  init: bits[1] = array_index(mapped, indices=[x], id=11)
  ret result: bits[1] = counted_for(init, trip_count=3, stride=1, body=visit, id=12)
}

top fn f(x: bits[1] id=13) -> bits[1] {
  ret result: bits[1] = invoke(x, to_apply=driver, id=14)
}"#;
    let package = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let clif = capture_prepared_clif(Some(&package), package.get_top_fn().unwrap())?;
    let pointer = clif.entry_function().signature.params[0];
    let scalar = AbiParam::new(types::I8);
    let mut direct = clif
        .functions
        .values()
        .filter(|f| !f.signature.returns.is_empty());
    let driver = direct.next().expect("driver can return a scalar directly");
    assert_eq!(driver.signature.params, [scalar, pointer, pointer]);
    assert_eq!(driver.signature.returns, [scalar]);
    assert!(direct.next().is_none());
    let result = compile_retained(&package)?
        .run_ir_values_with_events(&[IrValue::bool(true)], ExecutionOptions::collect_all())?;
    assert_eq!(result.value, IrValue::bool(false));
    let mut counts: Vec<_> = result
        .events
        .cover_counts
        .iter()
        .map(|hit| (hit.node_text_id, hit.count))
        .collect();
    counts.sort_unstable();
    assert_eq!(counts, [(2, 2), (6, 2)]);
    Ok(())
}

/// Mutate a planned ABI in both directions. Even a swap of two inputs
/// with the same layout must fail before generating a call.
#[test]
fn verify_rejects_inconsistent_function_bindings() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package test
top fn f(x: bits[8] id=1, y: bits[8] id=2) -> bits[8] {
  ret sum: bits[8] = add(x, y, id=3)
}"#;
    let package = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let body = Body::Function(package.get_top_fn().unwrap());
    let check = |corrupt: fn(&mut FunctionCallAbi)| -> Result<(), CompilerError> {
        let mut plans = plan_reachable_functions(Some(&package), body, NodeSchedule::Interpreter)?;
        let abi = &mut plans.plans.get_mut("f").unwrap().abi;
        let CallAbi::Function(f) = abi else {
            panic!("expected a function entry")
        };
        corrupt(f);
        assert!(abi.verify().is_err());
        Ok(())
    };
    check(|f| f.parameters.swap(0, 1))?;
    check(|f| {
        let NativeArgument::OutputBuffer { requirements, .. } = &mut f.native.arguments[1] else {
            panic!("expected an output buffer")
        };
        requirements.byte_count = 0;
    })?;
    check(|f| f.result = OutputLocation::ByPointer(ArgumentId(usize::MAX)))?;
    check(|f| {
        let NativeArgument::InputTable(entries) = &mut f.native.arguments[0] else {
            panic!("expected an input table")
        };
        // All logical inputs resolve, but another native entry claims x.
        entries.push(InputBuffer::Value {
            source: InputSource::FunctionArgument(0),
            requirements: BufferRequirements {
                byte_count: 1,
                alignment: 1,
            },
        });
    })?;
    Ok(())
}
