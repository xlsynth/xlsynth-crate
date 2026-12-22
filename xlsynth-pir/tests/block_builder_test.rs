// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use xlsynth_pir::block_eval::BlockEvaluator;
use xlsynth_pir::block_inline::inline_all_blocks_in_package;
use xlsynth_pir::block_transition::lower_block_transition;
use xlsynth_pir::block2fn::combinational_block_to_fn;
use xlsynth_pir::desugar_extensions::{desugar_extensions_in_graph, desugar_extensions_in_package};
use xlsynth_pir::ir::{
    Block, InstantiationKind, IrFormat, MemberType, NodePayload, OpaqueExternPort,
    OpaqueExternPortKind, Package, PackageMember, Type,
};
use xlsynth_pir::ir_builder::FunctionBatch;
use xlsynth_pir::ir_emit::format_ir_text;
use xlsynth_pir::ir_eval::{FnEvalResult, eval_fn_in_package};
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir::ir_rebase_ids::package_max_emitted_node_id;
use xlsynth_pir::ir_verify::verify_package;
use xlsynth_pir::{
    BValue, BlockBuilder, BlockCycleStep, BuilderError, FnBuilder, IrValue, NaryAddOptions,
    NaryAddTerm, NormalizeLeftOptions, RegisterWriteOptions, ResetBehavior,
};

fn bits(width: usize, value: u64) -> IrValue {
    IrValue::make_ubits(width, value).unwrap()
}

/// Checks that a builder-produced package verifies and roundtrips through PIR.
fn assert_pir_package(package: &Package) {
    verify_package(package).unwrap();
    let text = package.to_string();
    let parsed = Parser::new(&text).parse_and_validate_package().unwrap();
    assert_eq!(parsed.to_string(), text);
}

/// Checks both PIR roundtripping and compatibility with the pinned XLS parser.
fn assert_standard_package(package: &Package) {
    assert_pir_package(package);
    let text = package.to_string();
    xlsynth::IrPackage::parse_ir(&text, None)
        .unwrap_or_else(|error| panic!("XLS rejected builder output: {error}\n{text}"));
}

/// Evaluates an explicit combinational projection without changing its package.
fn evaluate_block(package: &Package, name: &str, args: &[IrValue]) -> FnEvalResult {
    let function = combinational_block_to_fn(package.get_block(name).unwrap()).unwrap();
    eval_fn_in_package(package, &function, args)
}

fn successful_value(result: FnEvalResult) -> IrValue {
    match result {
        FnEvalResult::Success(success) => success.value,
        FnEvalResult::Failure(failure) => panic!("unexpected evaluation failure: {failure:?}"),
    }
}

#[test]
fn empty_block_has_no_synthetic_return_or_data_ports() {
    let package = BlockBuilder::new("empty").build_package("empty").unwrap();
    assert_eq!(
        package.to_string(),
        include_str!("goldens/block_builder/empty.ir")
    );
    let block = package.get_top_block().unwrap();
    assert_eq!(block.nodes.len(), 1);
    assert!(block.ports.is_empty());
    assert_standard_package(&package);
}

#[test]
fn deferred_wires_roundtrip_and_reject_invalid_drivers() {
    let mut builder = BlockBuilder::new("forward");
    let wire = builder.declare_wire(Type::Bits(8)).unwrap();
    let inverted = builder.not(wire).unwrap();
    builder.output_port("out", inverted).unwrap();
    let input = builder.input_port("input", Type::Bits(8)).unwrap();
    let wrong_type = builder.literal(bits(1, 0)).unwrap();
    let foreign = BlockBuilder::new("other")
        .declare_wire(Type::Bits(8))
        .unwrap();
    assert_eq!(
        builder.drive_wire(wire, foreign),
        Err(BuilderError::ForeignValue)
    );
    assert!(builder.drive_wire(wire, wrong_type).is_err());
    assert!(builder.drive_wire(input, wire).is_err());
    builder.drive_wire(wire, input).unwrap();
    assert!(builder.drive_wire(wire, inverted).is_err());

    let package = builder.build_package("deferred").unwrap();
    assert_standard_package(&package);
    assert_eq!(
        successful_value(evaluate_block(&package, "forward", &[bits(8, 0xa5)])),
        bits(8, 0x5a)
    );
}

#[test]
fn unused_deferred_wires_still_require_a_driver() {
    let mut builder = BlockBuilder::new("undriven");
    let wire = builder.declare_wire(Type::Bits(8)).unwrap();
    let id = builder.value_id(wire).unwrap();
    assert_eq!(
        builder.build().unwrap_err(),
        BuilderError::InvalidOperation(format!("wire {id} has no driver"))
    );
}

#[test]
fn deferred_wire_alias_cycle_reports_pre_rebase_ids() {
    let mut builder = BlockBuilder::new("alias_cycle");
    let left = builder.declare_wire(Type::Bits(8)).unwrap();
    let right = builder.declare_wire(Type::Bits(8)).unwrap();
    builder.drive_wire(left, right).unwrap();
    builder.drive_wire(right, left).unwrap();
    let steps = [left, right]
        .into_iter()
        .map(|wire| BlockCycleStep {
            node_id: builder.value_id(wire).unwrap(),
            connection: None,
        })
        .collect();
    let mut existing = BlockBuilder::new("existing");
    existing.input_port("input", Type::Bits(8)).unwrap();
    let package = existing.build_package("existing").unwrap();
    assert_eq!(
        builder.build_in_package(&package).unwrap_err(),
        BuilderError::CombinationalCycle {
            block: "alias_cycle".into(),
            steps,
        }
    );
}

#[test]
fn aggregate_ports_late_inputs_and_output_sink_users_roundtrip() {
    let mut builder = BlockBuilder::new("aggregate");
    let x = builder.input_port("x", Type::Bits(129)).unwrap();
    let byte = builder.bit_slice(x, 64, 8).unwrap();
    let elements = builder
        .input_port("elements", Type::new_array(Type::Bits(3), 2))
        .unwrap();
    let zero = builder.literal(bits(1, 0)).unwrap();
    let element = builder.array_index(elements, zero).unwrap();
    let pair = builder.tuple(&[byte, element]).unwrap();
    let sink = builder.output_port("pair", pair).unwrap();
    assert_eq!(builder.get_type(sink).unwrap(), &Type::nil());
    builder.set_name(sink, "pair_sink").unwrap();
    let observed = builder.tuple(&[sink]).unwrap();
    builder.output_port("unit", observed).unwrap();
    let package = builder.build_package("aggregate_ports").unwrap();
    assert_eq!(
        package.to_string(),
        include_str!("goldens/block_builder/aggregate.ir")
    );
    assert_standard_package(&package);
    let input = IrValue::parse_typed("bits[129]:0xab0000000000000000").unwrap();
    let array = IrValue::parse_typed("[bits[3]:5, bits[3]:6]").unwrap();
    assert_eq!(
        successful_value(evaluate_block(&package, "aggregate", &[input, array])),
        IrValue::make_tuple(&[
            IrValue::make_tuple(&[bits(8, 0xab), bits(3, 5)]),
            IrValue::make_tuple(&[IrValue::make_tuple(&[])]),
        ])
    );
}

#[test]
fn register_feedback_caches_reads_and_supports_reset_and_enabled_multiwrites() {
    let mut builder = BlockBuilder::new("feedback");
    builder.clock_port("clk").unwrap();
    let reset = builder.input_port("rst", Type::Bits(1)).unwrap();
    let enable = builder.input_port("enable", Type::Bits(1)).unwrap();
    let data = builder.input_port("data", Type::Bits(8)).unwrap();
    builder
        .set_reset(
            reset,
            ResetBehavior {
                asynchronous: false,
                active_low: false,
            },
        )
        .unwrap();
    let state = builder
        .register("state", Type::Bits(8), Some(bits(8, 7)))
        .unwrap();
    let current = builder.register_read(state).unwrap();
    assert_eq!(builder.register_read(state).unwrap(), current);
    let next = builder.add(current, data).unwrap();
    let first = builder
        .register_write(
            state,
            next,
            RegisterWriteOptions {
                load_enable: Some(enable),
                reset: Some(reset),
            },
        )
        .unwrap();
    assert_eq!(builder.get_type(first).unwrap(), &Type::nil());
    let disabled = builder.not(enable).unwrap();
    builder
        .register_write(
            state,
            data,
            RegisterWriteOptions {
                load_enable: Some(disabled),
                reset: Some(reset),
            },
        )
        .unwrap();
    builder.output_port("value", current).unwrap();
    let package = builder.build_package("register_feedback").unwrap();
    assert_eq!(
        package.to_string(),
        include_str!("goldens/block_builder/feedback.ir")
    );
    assert_standard_package(&package);
    let block = package.get_top_block().unwrap();
    assert_eq!(
        block
            .nodes
            .iter()
            .filter(|node| matches!(node.payload, NodePayload::RegisterRead { .. }))
            .count(),
        1
    );
    assert_eq!(
        block
            .nodes
            .iter()
            .filter(|node| matches!(node.payload, NodePayload::RegisterWrite { .. }))
            .count(),
        2
    );
}

/// Records the common operation state around a rejected resource request.
fn assert_rejected<T>(
    builder: &mut BlockBuilder,
    request: impl FnOnce(&mut BlockBuilder) -> Result<T, BuilderError>,
) {
    let last = builder.last_value();
    let ty = last.map(|value| builder.get_type(value).unwrap().clone());
    assert!(request(builder).is_err());
    assert_eq!(builder.last_value(), last);
    assert_eq!(
        builder
            .last_value()
            .map(|value| builder.get_type(value).unwrap().clone()),
        ty
    );
}

/// Interleaves failed requests without changing the successfully built graph.
fn build_recoverable(inject_failures: bool) -> Block {
    let mut builder = BlockBuilder::new("recoverable");
    builder.clock_port("clk").unwrap();
    let reset = builder.input_port("rst", Type::Bits(1)).unwrap();
    let data = builder.input_port("data", Type::Bits(8)).unwrap();
    builder
        .set_reset(
            reset,
            ResetBehavior {
                asynchronous: false,
                active_low: false,
            },
        )
        .unwrap();
    if inject_failures {
        assert_rejected(&mut builder, |builder| builder.clock_port("second_clock"));
        assert_rejected(&mut builder, |builder| {
            builder.input_port("data", Type::Bits(8))
        });
        assert_rejected(&mut builder, |builder| {
            builder.input_port("invalid name", Type::Bits(8))
        });
        assert_rejected(&mut builder, |builder| {
            builder.input_port("overflow", Type::new_array(Type::Bits(usize::MAX), 2))
        });
        assert_rejected(&mut builder, |builder| {
            builder.set_reset(
                data,
                ResetBehavior {
                    asynchronous: false,
                    active_low: false,
                },
            )
        });
        assert_rejected(&mut builder, |builder| {
            builder.register("state", Type::Bits(8), Some(bits(7, 0)))
        });
    }
    let state = builder
        .register("state", Type::Bits(8), Some(bits(8, 0)))
        .unwrap();
    let current = builder.register_read(state).unwrap();
    builder.set_name(current, "second_clock").unwrap();
    if inject_failures {
        assert_rejected(&mut builder, |builder| {
            builder.register("state", Type::Bits(8), None)
        });
        assert_rejected(&mut builder, |builder| {
            builder.register_write(
                state,
                reset,
                RegisterWriteOptions {
                    load_enable: None,
                    reset: Some(reset),
                },
            )
        });
        assert_rejected(&mut builder, |builder| {
            builder.register_write(
                state,
                data,
                RegisterWriteOptions {
                    load_enable: Some(data),
                    reset: Some(reset),
                },
            )
        });
        assert_rejected(&mut builder, |builder| builder.bit_slice(data, 7, 2));
        assert_rejected(&mut builder, |builder| {
            builder.output_port("result", foreign_value())
        });
    }
    builder
        .register_write(
            state,
            data,
            RegisterWriteOptions {
                load_enable: None,
                reset: Some(reset),
            },
        )
        .unwrap();
    builder.set_name(data, "data_node").unwrap();
    if inject_failures {
        // Renaming an alias never releases the semantic input port name.
        assert_rejected(&mut builder, |builder| builder.set_name(current, "data"));
    }
    builder.output_port("result", current).unwrap();
    builder.build().unwrap()
}

fn foreign_value() -> BValue {
    FnBuilder::new("foreign").param("x", Type::Bits(8)).unwrap()
}

#[test]
fn rejected_requests_do_not_allocate_ids_reserve_names_or_poison_resources() {
    let baseline = build_recoverable(false);
    let recovered = build_recoverable(true);
    assert_eq!(recovered.to_string(), baseline.to_string());
    assert_eq!(recovered.ports, baseline.ports);
    assert_eq!(recovered.reset, baseline.reset);
    assert_eq!(recovered.nodes.len(), baseline.nodes.len());
}

fn leaf_block() -> Block {
    let mut builder = BlockBuilder::new("leaf");
    let input = builder.input_port("x", Type::Bits(8)).unwrap();
    let result = builder.not(input).unwrap();
    builder.output_port("y", result).unwrap();
    builder.build().unwrap()
}

fn parent_builder(name: &str, leaf: &Block) -> BlockBuilder {
    let mut builder = BlockBuilder::new(name);
    let input = builder.input_port("x", Type::Bits(8)).unwrap();
    let instance = builder.instantiate("child", leaf).unwrap();
    builder.instantiation_input(instance, "x", input).unwrap();
    let output = builder.instantiation_output(instance, "y").unwrap();
    assert_eq!(builder.instantiation_output(instance, "y").unwrap(), output);
    builder.output_port("y", output).unwrap();
    builder
}

#[test]
fn hierarchy_finalization_rebases_ids_and_preserves_package_top() {
    let leaf = leaf_block();
    let mut package = Package {
        name: "hierarchy".to_string(),
        file_table: xlsynth_pir::ir::FileTable::new(),
        members: vec![PackageMember::Block(leaf.clone())],
        top: Some(("leaf".to_string(), MemberType::Block)),
    };
    let maximum = package_max_emitted_node_id(&package);
    let original_top = package.top.clone();
    parent_builder("parent", &leaf)
        .build_into_package(&mut package)
        .unwrap();
    assert_eq!(package.top, original_top);
    assert!(
        package
            .get_block("parent")
            .unwrap()
            .nodes
            .iter()
            .filter(|node| !matches!(node.payload, NodePayload::Nil))
            .all(|node| node.text_id > maximum)
    );
    let before = package.to_string();
    let detached = parent_builder("detached", &leaf)
        .build_in_package(&package)
        .unwrap();
    assert_eq!(package.to_string(), before);
    package.members.push(PackageMember::Block(detached));
    assert_standard_package(&package);
    package.set_top_block("parent").unwrap();
    inline_all_blocks_in_package(&mut package).unwrap();
    assert_eq!(
        successful_value(evaluate_block(&package, "parent", &[bits(8, 0xa5)])),
        bits(8, 0x5a)
    );
}

#[test]
fn foreign_handles_and_invalid_instantiation_connections_are_transactional() {
    let leaf = leaf_block();
    let mut foreign = BlockBuilder::new("foreign");
    let foreign_register = foreign.register("r", Type::Bits(8), None).unwrap();
    let foreign_instance = foreign.instantiate("child", &leaf).unwrap();
    let foreign_input = foreign.input_port("x", Type::Bits(8)).unwrap();
    let mut builder = BlockBuilder::new("parent");
    let input = builder.input_port("x", Type::Bits(8)).unwrap();
    let narrow = builder.input_port("flag", Type::Bits(1)).unwrap();
    let instance = builder.instantiate("child", &leaf).unwrap();
    assert_rejected(&mut builder, |builder| {
        builder.register_read(foreign_register)
    });
    assert_rejected(&mut builder, |builder| {
        builder.register_write(foreign_register, input, RegisterWriteOptions::default())
    });
    assert_rejected(&mut builder, |builder| {
        builder.instantiation_output(foreign_instance, "y")
    });
    assert_rejected(&mut builder, |builder| {
        builder.instantiation_input(foreign_instance, "x", input)
    });
    assert_rejected(&mut builder, |builder| {
        builder.instantiation_input(instance, "x", foreign_input)
    });
    assert_rejected(&mut builder, |builder| {
        builder.instantiation_input(instance, "x", narrow)
    });
    assert_rejected(&mut builder, |builder| {
        builder.instantiation_input(instance, "missing", input)
    });
    assert_rejected(&mut builder, |builder| {
        builder.instantiation_output(instance, "missing")
    });
    assert_rejected(&mut builder, |builder| builder.instantiate("child", &leaf));
    builder.instantiation_input(instance, "x", input).unwrap();
    assert_rejected(&mut builder, |builder| {
        builder.instantiation_input(instance, "x", input)
    });
    let output = builder.instantiation_output(instance, "y").unwrap();
    builder.output_port("y", output).unwrap();
    let mut package = Package {
        name: "connections".to_string(),
        file_table: xlsynth_pir::ir::FileTable::new(),
        members: vec![PackageMember::Block(leaf)],
        top: None,
    };
    builder.build_into_package(&mut package).unwrap();
    assert_standard_package(&package);
    let mut function = FnBuilder::new("function");
    assert_eq!(function.not(input), Err(BuilderError::ForeignValue));
}

#[test]
fn package_finalization_rejects_missing_or_mismatched_declarations_atomically() {
    let leaf = leaf_block();
    assert!(parent_builder("standalone", &leaf).build().is_err());
    let mut package = Package {
        name: "checks".to_string(),
        file_table: xlsynth_pir::ir::FileTable::new(),
        members: Vec::new(),
        top: None,
    };
    let before = package.to_string();
    assert!(
        parent_builder("missing", &leaf)
            .build_into_package(&mut package)
            .is_err()
    );
    assert_eq!(package.to_string(), before);
    package.members.push(PackageMember::Block(leaf.clone()));
    let before = package.to_string();
    let mut duplicate = BlockBuilder::new("leaf");
    duplicate.input_port("x", Type::Bits(8)).unwrap();
    assert!(duplicate.build_into_package(&mut package).is_err());
    assert_eq!(package.to_string(), before);
    let mut changed = BlockBuilder::new("leaf");
    let input = changed.input_port("renamed", Type::Bits(8)).unwrap();
    changed.output_port("y", input).unwrap();
    let changed = changed.build().unwrap();
    package.members[0] = PackageMember::Block(changed);
    let before = package.to_string();
    assert!(
        parent_builder("mismatched", &leaf)
            .build_into_package(&mut package)
            .is_err()
    );
    assert_eq!(package.to_string(), before);
}

/// Connects a leaf output back to its own input through the parent.
fn feedback_builder(name: &str, leaf: &Block) -> BlockBuilder {
    let mut builder = BlockBuilder::new(name);
    let inst = builder.instantiate("u", leaf).unwrap();
    let out = builder.instantiation_output(inst, "y").unwrap();
    builder.instantiation_input(inst, "x", out).unwrap();
    builder
}

#[test]
fn batch_checks_parent_cycles_and_can_retry_the_same_name() {
    let leaf = leaf_block();
    let mut package = Package {
        name: "hierarchy".into(),
        file_table: xlsynth_pir::ir::FileTable::new(),
        members: vec![PackageMember::Block(leaf.clone())],
        top: Some(("leaf".into(), MemberType::Block)),
    };
    let mut expected = package.clone();
    let mut batch = FunctionBatch::new(&mut package).unwrap();
    for name in ["first", "second"] {
        assert!(matches!(
            batch.append_block(feedback_builder(name, &leaf)),
            Err(BuilderError::CombinationalCycle { .. })
        ));
        batch.append_block(parent_builder(name, &leaf)).unwrap();
        parent_builder(name, &leaf)
            .build_into_package(&mut expected)
            .unwrap();
    }
    assert_eq!(package.to_string(), expected.to_string());
    assert_standard_package(&package);
}

#[test]
fn new_batch_rechecks_a_child_edited_between_batches() {
    let mut constant = BlockBuilder::new("leaf");
    constant.input_port("x", Type::Bits(8)).unwrap();
    let zero = constant.literal(bits(8, 0)).unwrap();
    constant.output_port("y", zero).unwrap();
    let mut package = constant.build_package("edited").unwrap();
    let mut batch = FunctionBatch::new(&mut package).unwrap();
    let parent = parent_builder("first", batch.package().get_block("leaf").unwrap());
    batch.append_block(parent).unwrap();

    // Same ports and IDs, but the new output depends on the input.
    *package.get_block_mut("leaf").unwrap() = leaf_block();
    let feedback = feedback_builder("second", package.get_block("leaf").unwrap());
    let mut next = FunctionBatch::new(&mut package).unwrap();
    assert!(matches!(
        next.append_block(feedback),
        Err(BuilderError::CombinationalCycle { .. })
    ));
}

#[test]
fn batch_resolves_preexisting_function_and_block_with_the_same_name() {
    let source = r#"package mixed
fn shared(a: bits[4] id=1) -> bits[4] {
  ret inverse: bits[4] = not(a, id=2)
}
block shared(x: bits[8], y: bits[8]) {
  x: bits[8] = input_port(name=x, id=3)
  y: () = output_port(x, name=y, id=4)
}
"#;
    let mut package = Parser::new(source).parse_and_verify_package().unwrap();
    let mut batch = FunctionBatch::new(&mut package).unwrap();
    let mut wrapper = parent_builder("wrapper", batch.package().get_block("shared").unwrap());
    let arg = wrapper.input_port("arg", Type::Bits(4)).unwrap();
    let call = wrapper
        .invoke(batch.package().get_fn("shared").unwrap(), &[arg])
        .unwrap();
    wrapper.output_port("called", call).unwrap();
    batch.append_block(wrapper).unwrap();

    assert!(matches!(
        batch.append_block(BlockBuilder::new("shared")),
        Err(BuilderError::DuplicateName(_))
    ));
    let mut function = FnBuilder::new("after_wrapper");
    let x = function.param("x", Type::Bits(8)).unwrap();
    batch.append(function, x).unwrap();
    assert_pir_package(&package);
}

#[test]
fn batch_extern_model_bindings_are_checked_transactionally() {
    let mut package = BlockBuilder::new("model_a")
        .build_package("extern_models")
        .unwrap();
    BlockBuilder::new("model_b")
        .build_into_package(&mut package)
        .unwrap();
    let model_a = package.get_block("model_a").unwrap().clone();
    let model_b = package.get_block("model_b").unwrap().clone();
    let parameters = BTreeMap::from([("WIDTH".to_string(), "8".to_string())]);
    let mut initial = BlockBuilder::new("initial");
    initial
        .instantiate_extern_block_with_parameters("u", &model_a, "rtl", parameters.clone())
        .unwrap();
    initial.build_into_package(&mut package).unwrap();

    let mut batch = FunctionBatch::new(&mut package).unwrap();
    let before = batch.package().to_string();
    let mut rejected = BlockBuilder::new("candidate");
    rejected
        .instantiate_extern_block("fresh", &model_a, "fresh_rtl")
        .unwrap();
    rejected
        .instantiate_extern_block_with_parameters("bad", &model_b, "rtl", parameters.clone())
        .unwrap();
    let error = batch.append_block(rejected).unwrap_err();
    assert_eq!(
        error,
        BuilderError::InvalidOperation(
            "external module 'rtl' with parameter overrides {WIDTH:\"8\"} uses behavioral model \
             'model_a' in instance 'initial.u' and conflicting model 'model_b' in instance \
             'candidate.bad'"
                .to_string()
        )
    );
    assert_eq!(batch.package().to_string(), before);

    // A rejected candidate must not register either its name or its fresh
    // binding.
    let mut retry = BlockBuilder::new("candidate");
    retry
        .instantiate_extern_block("fresh", &model_b, "fresh_rtl")
        .unwrap();
    retry
        .instantiate_extern_block_with_parameters("valid", &model_a, "rtl", parameters)
        .unwrap();
    retry
        .instantiate_extern_block_with_parameters(
            "different_width",
            &model_b,
            "rtl",
            BTreeMap::from([("WIDTH".to_string(), "16".to_string())]),
        )
        .unwrap();
    batch.append_block(retry).unwrap();

    let mut conflict = BlockBuilder::new("within_candidate");
    conflict
        .instantiate_extern_block("first", &model_a, "new_rtl")
        .unwrap();
    conflict
        .instantiate_extern_block("second", &model_b, "new_rtl")
        .unwrap();
    assert!(batch.append_block(conflict).is_err());
    let mut retry = BlockBuilder::new("within_candidate");
    retry
        .instantiate_extern_block("valid", &model_b, "new_rtl")
        .unwrap();
    batch.append_block(retry).unwrap();
    assert_pir_package(&package);
}

#[test]
fn batch_handles_behavioral_and_opaque_extern_inouts() {
    let ty = Type::Bits(8);
    let mut leaf = BlockBuilder::new("model");
    let pin = leaf.declare_inout_net("pin", ty.clone()).unwrap();
    leaf.ext_inout_port("pad", ty.clone(), pin).unwrap();
    let mut package = leaf.build_package("inouts").unwrap();
    let model = package.get_block("model").unwrap().clone();
    let mut batch = FunctionBatch::new(&mut package).unwrap();
    let mut wrapper = BlockBuilder::new("wrapper");
    let bus = wrapper.declare_inout_net("bus", ty.clone()).unwrap();
    wrapper.ext_inout_port("pad", ty.clone(), bus).unwrap();
    let behavioral = wrapper
        .instantiate_extern_block("behavioral", &model, "modeled_rtl")
        .unwrap();
    wrapper.bind_inout_net(behavioral, "pad", bus).unwrap();
    let opaque = wrapper
        .instantiate_opaque_extern_block(
            "opaque",
            "opaque_rtl",
            vec![OpaqueExternPort {
                name: "pad".to_string(),
                kind: OpaqueExternPortKind::Inout(ty),
            }],
        )
        .unwrap();
    wrapper.bind_inout_net(opaque, "pad", bus).unwrap();
    batch.append_block(wrapper).unwrap();
    assert_pir_package(&package);
}

#[test]
fn batch_follows_behavioral_extern_dependencies_but_stops_at_opaque_instances() {
    let model = leaf_block();
    let mut package = Package {
        name: "external_cycles".to_string(),
        file_table: xlsynth_pir::ir::FileTable::new(),
        members: vec![PackageMember::Block(model.clone())],
        top: None,
    };
    let mut batch = FunctionBatch::new(&mut package).unwrap();
    let mut feedback = BlockBuilder::new("feedback");
    let instance = feedback
        .instantiate_extern_block("u", &model, "external_rtl")
        .unwrap();
    let output = feedback.instantiation_output(instance, "y").unwrap();
    feedback.instantiation_input(instance, "x", output).unwrap();
    assert!(matches!(
        batch.append_block(feedback),
        Err(BuilderError::CombinationalCycle { .. })
    ));

    let mut opaque = BlockBuilder::new("feedback");
    let instance = opaque
        .instantiate_opaque_extern_block(
            "u",
            "external_rtl",
            vec![
                OpaqueExternPort {
                    name: "x".to_string(),
                    kind: OpaqueExternPortKind::Input(Type::Bits(8)),
                },
                OpaqueExternPort {
                    name: "y".to_string(),
                    kind: OpaqueExternPortKind::Output(Type::Bits(8)),
                },
            ],
        )
        .unwrap();
    let output = opaque.instantiation_output(instance, "y").unwrap();
    opaque.instantiation_input(instance, "x", output).unwrap();
    batch.append_block(opaque).unwrap();
    assert_pir_package(&package);
}

#[test]
fn batch_id_overflow_leaves_ids_and_names_available_for_retry() {
    let mut existing = BlockBuilder::new("existing");
    existing.input_port("x", Type::Bits(1)).unwrap();
    let mut package = existing.build_package("ids").unwrap();
    let block = package.get_block_mut("existing").unwrap();
    let input = block.get_input_port("x").unwrap();
    block.get_node_mut(input).text_id = usize::MAX;
    let mut batch = FunctionBatch::new(&mut package).unwrap();
    let before = batch.package().to_string();
    let mut rejected = BlockBuilder::new("addition");
    rejected.input_port("x", Type::Bits(1)).unwrap();
    assert!(batch.append_block(rejected).is_err());
    assert_eq!(batch.package().to_string(), before);
    batch.append_block(BlockBuilder::new("addition")).unwrap();
    assert_pir_package(&package);
}

#[test]
fn package_id_overflow_leaves_the_destination_unchanged() {
    let mut existing = BlockBuilder::new("existing");
    existing.input_port("x", Type::Bits(1)).unwrap();
    let mut package = existing.build_package("ids").unwrap();
    let block = package.get_block_mut("existing").unwrap();
    let input = block.get_input_port("x").unwrap();
    block.get_node_mut(input).text_id = usize::MAX;
    verify_package(&package).unwrap();
    let before = package.to_string();
    let mut addition = BlockBuilder::new("addition");
    addition.input_port("x", Type::Bits(1)).unwrap();
    assert!(addition.build_into_package(&mut package).is_err());
    assert_eq!(package.to_string(), before);
}

#[test]
fn shared_calls_and_loops_use_package_signatures_and_wide_values() {
    let mut step = FnBuilder::new("step");
    step.param("i", Type::Bits(3)).unwrap();
    let carry = step.param("carry", Type::Bits(129)).unwrap();
    let delta = step.param("delta", Type::Bits(129)).unwrap();
    let result = step.add(carry, delta).unwrap();
    let mut package = step.build_package(result, "calls").unwrap();
    let mut negate = FnBuilder::new("negate");
    let input = negate.param("x", Type::Bits(129)).unwrap();
    let result = negate.neg(input).unwrap();
    negate.build_into_package(result, &mut package).unwrap();
    let mut builder = BlockBuilder::new("wrapper");
    let input = builder.input_port("x", Type::Bits(129)).unwrap();
    let delta = builder.input_port("delta", Type::Bits(129)).unwrap();
    let initial = builder
        .invoke(package.get_fn("negate").unwrap(), &[input])
        .unwrap();
    let result = builder
        .counted_for(initial, 3, 2, package.get_fn("step").unwrap(), &[delta])
        .unwrap();
    builder.output_port("y", result).unwrap();
    builder.build_into_package(&mut package).unwrap();
    assert_standard_package(&package);
    assert_eq!(
        successful_value(evaluate_block(
            &package,
            "wrapper",
            &[bits(129, 5), bits(129, 7)]
        )),
        bits(129, 16)
    );
}

#[test]
fn shared_effects_and_all_extensions_survive_block_desugaring() {
    let mut builder = BlockBuilder::new("extensions");
    let x = builder.input_port("x", Type::Bits(8)).unwrap();
    let y = builder.input_port("y", Type::Bits(8)).unwrap();
    let condition = builder.input_port("condition", Type::Bits(1)).unwrap();
    let token = builder.after_all(&[]).unwrap();
    let token = builder
        .assert(token, condition, "condition must hold", "condition_check")
        .unwrap();
    builder.trace(token, condition, "x={:x}", &[x], 0).unwrap();
    builder.cover(condition, "active").unwrap();
    let gate = builder.gate(condition, x).unwrap();
    let partial = builder.umulp(x, y, 16).unwrap();
    let bitwise = builder.and_all(&[x, y, x]).unwrap();
    let carry = builder.ext_carry_out(x, y, condition).unwrap();
    let encoded = builder.ext_prio_encode(x, true).unwrap();
    let clz = builder.ext_clz(x, 2, 5).unwrap();
    let normalized = builder
        .ext_normalize_left(
            x,
            NormalizeLeftOptions {
                normalized_bit_count: 12,
                shift_offset: 0,
                clz_bit_count: Some(4),
            },
        )
        .unwrap();
    let mask = builder.ext_mask_low(y, 8).unwrap();
    let sum = builder
        .ext_nary_add(
            &[NaryAddTerm::unsigned(x), NaryAddTerm::signed(y).negate()],
            NaryAddOptions::new(9),
        )
        .unwrap();
    let result = builder
        .tuple(&[
            gate, partial, bitwise, carry, encoded, clz, normalized, mask, sum,
        ])
        .unwrap();
    builder.output_port("result", result).unwrap();
    let package = builder.build_package("extensions").unwrap();
    verify_package(&package).unwrap();
    let operators = package
        .get_top_block()
        .unwrap()
        .nodes
        .iter()
        .map(|node| node.payload.get_operator())
        .collect::<BTreeSet<_>>();
    for operation in [
        "ext_carry_out",
        "ext_prio_encode",
        "ext_clz",
        "ext_normalize_left",
        "ext_mask_low",
        "ext_nary_add",
    ] {
        assert!(operators.contains(operation), "missing {operation}");
    }
    let mut desugared = package.clone();
    desugar_extensions_in_package(&mut desugared).unwrap();
    assert_standard_package(&desugared);
    for (x, y, active) in [(0, 0, 1), (0xff, 0x80, 1), (7, 9, 0)] {
        let args = [bits(8, x), bits(8, y), bits(1, active)];
        assert_eq!(
            evaluate_block(&package, "extensions", &args),
            evaluate_block(&desugared, "extensions", &args)
        );
    }
}

#[test]
fn extern_instantiation_uses_typed_signature_components() {
    let mut foreign = FnBuilder::new("foreign");
    let input = foreign
        .param(
            "arg",
            Type::Tuple(vec![Box::new(Type::Bits(8)), Box::new(Type::Bits(1))]),
        )
        .unwrap();
    let mut package = foreign.build_package(input, "externs").unwrap();
    package.get_fn_mut("foreign").unwrap().outer_attrs.push(r#"#[ffi_proto("""code_template: "external_cell {fn} (.value({arg.0}), .result({return.0}));"
""")]"#.parse().unwrap());
    let mut builder = BlockBuilder::new("wrapper");
    let input = builder.input_port("data", Type::Bits(8)).unwrap();
    let instance = builder
        .instantiate_extern("external", package.get_fn("foreign").unwrap())
        .unwrap();
    builder
        .instantiation_input(instance, "arg.0", input)
        .unwrap();
    let output = builder.instantiation_output(instance, "return.0").unwrap();
    assert_eq!(builder.get_type(output).unwrap(), &Type::Bits(8));
    builder.output_port("result", output).unwrap();
    builder.build_into_package(&mut package).unwrap();
    // The pinned libxls parser does not accept the existing PIR extern
    // `foreign_function=` declaration syntax; native verification and
    // roundtripping still exercise the builder's typed external interface.
    assert_pir_package(&package);
}

#[test]
fn extern_finalization_rejects_renamed_unconnected_parameters_with_identical_types() {
    let make_function = |parameter_name: &str| {
        let mut builder = FnBuilder::new("external_value");
        builder.param(parameter_name, Type::Bits(8)).unwrap();
        let result = builder.literal(bits(8, 42)).unwrap();
        builder.build(result).unwrap()
    };
    let declared = make_function("before");
    let mut wrapper = BlockBuilder::new("wrapper");
    let instance = wrapper.instantiate_extern("external", &declared).unwrap();
    let output = wrapper.instantiation_output(instance, "return").unwrap();
    wrapper.output_port("result", output).unwrap();
    // Leaving the parameter unconnected ensures the signature snapshot, not
    // ordinary connection validation, catches this named-interface change.
    let mut package = Package {
        name: "changed_interface".to_string(),
        file_table: xlsynth_pir::ir::FileTable::new(),
        members: vec![PackageMember::Function(make_function("after"))],
        top: None,
    };
    verify_package(&package).unwrap();
    let before = package.to_string();
    assert!(wrapper.build_into_package(&mut package).is_err());
    assert_eq!(package.to_string(), before);
}

#[test]
fn extern_block_module_name_defaults_to_the_model_name_in_canonical_ir() {
    let canonical = r#"package external_module_name

block model() {
}

top block parent() {
  instantiation u(block=model, kind=behavioral_extern_block)
}
"#;
    let explicit = canonical.replace(
        "block=model, kind=behavioral_extern_block",
        "block=model, module_name=model, kind=behavioral_extern_block",
    );
    for source in [canonical, explicit.as_str()] {
        let package = Parser::new(source).parse_and_verify_package().unwrap();
        assert_eq!(package.to_string(), canonical);
    }
}

#[test]
fn xls_formats_reject_external_block_bindings_without_dropping_them() {
    for binding in [
        "block=model, kind=behavioral_extern_block",
        "module_name=vendor_cell, ports={}, kind=opaque_extern_block",
    ] {
        let text = format!(
            "package bindings\n\nblock model() {{\n}}\n\ntop block wrapper() {{\n  instantiation u({binding})\n}}\n"
        );
        let package = Parser::new(&text).parse_and_verify_package().unwrap();
        for format in [IrFormat::XLS_COMPATIBLE, IrFormat::XLS_COMPATIBLE_WITH_FFI] {
            let error = package.emit_ir(format).unwrap_err().to_string();
            assert!(error.contains("wrapper.u"), "{error}");
        }
        assert_eq!(package.emit_ir(IrFormat::Pir).unwrap(), text);
    }
}

#[test]
fn emission_orders_dependencies_after_in_place_lowering() {
    let mut package = Parser::new(
        r#"package arithmetic

top fn carry(a: bits[8] id=1, b: bits[8] id=2, c: bits[1] id=3) -> bits[1] {
  ret r: bits[1] = ext_carry_out(a, b, c, id=4)
}
"#,
    )
    .parse_and_verify_package()
    .unwrap();
    desugar_extensions_in_graph(package.members[0].graph_mut()).unwrap();
    assert!(!package.uses_pir_extensions());
    for format in [
        IrFormat::Pir,
        IrFormat::XLS_COMPATIBLE,
        IrFormat::XLS_COMPATIBLE_WITH_FFI,
    ] {
        let text = package.emit_ir(format).unwrap();
        xlsynth::IrPackage::parse_ir(&text, None).unwrap();
    }
}

#[test]
fn standalone_block_emission_preserves_top_and_requires_space_for_helpers() {
    let text = r#"top block carry(x: bits[8], y: bits[8], cin: bits[1], cout: bits[1]) {
  x: bits[8] = input_port(name=x, id=1)
  y: bits[8] = input_port(name=y, id=2)
  cin: bits[1] = input_port(name=cin, id=3)
  r: bits[1] = ext_carry_out(x, y, cin, id=4)
  cout: () = output_port(r, name=cout, id=5)
}"#;
    assert_eq!(format_ir_text(text, IrFormat::Pir).unwrap(), text);
    let lowered = format_ir_text(text, IrFormat::XLS_COMPATIBLE).unwrap();
    let package = format!("package arithmetic\n\n{lowered}\n");
    xlsynth::IrPackage::parse_ir(&package, None).unwrap();
    let parsed = Parser::new(&package).parse_and_verify_package().unwrap();
    assert_eq!(parsed.get_top_block().unwrap().name, "carry");
    assert_eq!(
        format_ir_text(&lowered, IrFormat::XLS_COMPATIBLE_WITH_FFI).unwrap(),
        lowered
    );
    let error = format_ir_text(text, IrFormat::XLS_COMPATIBLE_WITH_FFI).unwrap_err();
    assert!(error.contains("require a package"), "{error}");
    assert!(format_ir_text(&format!("{text} {text}"), IrFormat::Pir).is_err());
}

#[test]
fn xls_emission_allocates_extension_ids_across_the_package() {
    let text = r#"package multi

fn carry(a: bits[8] id=1, b: bits[8] id=2, c: bits[1] id=3) -> bits[1] {
  ret r: bits[1] = ext_carry_out(a, b, c, id=4)
}

top block add(x: bits[8], y: bits[8], cin: bits[1], cout: bits[1]) {
  x: bits[8] = input_port(name=x, id=5)
  y: bits[8] = input_port(name=y, id=6)
  cin: bits[1] = input_port(name=cin, id=7)
  r: bits[1] = ext_carry_out(x, y, cin, id=8)
  cout: () = output_port(r, name=cout, id=9)
}
"#;
    let pkg = Parser::new(text).parse_and_verify_package().unwrap();
    let exported = pkg.emit_ir(IrFormat::XLS_COMPATIBLE).unwrap();
    let lowered = Parser::new(&exported).parse_and_verify_package().unwrap();
    assert!(!lowered.uses_pir_extensions());
    assert_standard_package(&lowered);
    assert_eq!(pkg.emit_ir(IrFormat::Pir).unwrap(), text);
}

#[test]
fn extern_block_builder_keeps_named_parameter_overrides() {
    let mut package = BlockBuilder::new("model")
        .build_package("extern_models")
        .unwrap();
    let model = package.get_block("model").unwrap();
    let mut parent = BlockBuilder::new("wrapper");
    for (name, value) in [("bad-name", "42"), ("WIDTH", " ")] {
        assert!(
            parent
                .instantiate_extern_block_with_parameters(
                    "u",
                    model,
                    "rtl",
                    BTreeMap::from([(name.to_string(), value.to_string())]),
                )
                .is_err()
        );
    }
    parent
        .instantiate_extern_block_with_parameters(
            "u",
            model,
            "rtl",
            BTreeMap::from([
                ("WIDTH".to_string(), "42".to_string()),
                ("BAR".to_string(), "0".to_string()),
            ]),
        )
        .unwrap();
    parent.build_into_package(&mut package).unwrap();
    package.set_top_block("wrapper").unwrap();
    assert_eq!(
        package.to_string(),
        r#"package extern_models

block model() {
}

top block wrapper() {
  instantiation u(block=model, module_name=rtl, parameters={BAR:"0", WIDTH:"42"}, kind=behavioral_extern_block)
}
"#
    );
    assert_pir_package(&package);
}

#[test]
fn instance_feedback_tracks_nested_helper_return_fields_at_each_call() {
    let source = r#"package projected_calls

fn fields(a: bits[1] id=1, b: bits[1] id=2) -> (bits[1], (bits[1], bits[1])) {
  both: bits[1] = xor(a, b, id=3)
  nested: (bits[1], bits[1]) = tuple(b, both, id=4)
  ret result: (bits[1], (bits[1], bits[1])) = tuple(a, nested, id=5)
}

fn nested_fields(a: bits[1] id=6, b: bits[1] id=7) -> (bits[1], bits[1]) {
  result: (bits[1], (bits[1], bits[1])) = invoke(a, b, to_apply=fields, id=8)
  ret nested: (bits[1], bits[1]) = tuple_index(result, index=1, id=9)
}

block child(x: bits[1], y: bits[1], straight: bits[1], swapped: bits[1], parity: bits[1]) {
  x: bits[1] = input_port(name=x, id=10)
  y: bits[1] = input_port(name=y, id=11)
  xy: (bits[1], bits[1]) = invoke(x, y, to_apply=nested_fields, id=12)
  yx: (bits[1], bits[1]) = invoke(y, x, to_apply=nested_fields, id=13)
  first_xy: bits[1] = tuple_index(xy, index=0, id=14)
  first_yx: bits[1] = tuple_index(yx, index=0, id=15)
  both_xy: bits[1] = tuple_index(xy, index=1, id=16)
  straight: () = output_port(first_xy, name=straight, id=17)
  swapped: () = output_port(first_yx, name=swapped, id=18)
  parity: () = output_port(both_xy, name=parity, id=19)
}
"#;
    let package = Parser::new(source).parse_and_verify_package().unwrap();
    let child = package.get_block("child").unwrap();
    for (output, dependent_inputs) in [
        ("straight", &["y"][..]),
        ("swapped", &["x"][..]),
        ("parity", &["x", "y"][..]),
    ] {
        for feedback_input in ["x", "y"] {
            let mut parent = BlockBuilder::new("parent");
            let data = parent.input_port("data", Type::Bits(1)).unwrap();
            let instance = parent.instantiate("u", child).unwrap();
            let feedback = parent.instantiation_output(instance, output).unwrap();
            for other in ["straight", "swapped", "parity"] {
                if other != output {
                    parent.instantiation_output(instance, other).unwrap();
                }
            }
            for input in ["x", "y"] {
                let value = if input == feedback_input {
                    feedback
                } else {
                    data
                };
                parent.instantiation_input(instance, input, value).unwrap();
            }
            let result = parent.build_in_package(&package);
            if dependent_inputs.contains(&feedback_input) {
                let error = result.unwrap_err();
                assert!(
                    matches!(&error, BuilderError::CombinationalCycle { block, steps }
                        if block == "parent" && steps.iter().any(|step| step.connection.as_ref()
                            .is_some_and(|c| c.instance == "u" && c.input_port == feedback_input
                                && c.output_port == output))),
                    "{error}"
                );
            } else {
                result.unwrap();
            }
        }
    }
}

#[test]
fn instance_feedback_distinguishes_combinational_cycles_from_registered_state() {
    for (registered, external) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut child = BlockBuilder::new("child");
        let input = child.input_port("data", Type::Bits(8)).unwrap();
        let value = if registered {
            child.clock_port("clk").unwrap();
            let state = child.register("state", Type::Bits(8), None).unwrap();
            let value = child.register_read(state).unwrap();
            child
                .register_write(state, input, RegisterWriteOptions::default())
                .unwrap();
            value
        } else {
            child.not(input).unwrap()
        };
        child.output_port("result", value).unwrap();
        let mut package = child.build_package("feedback").unwrap();
        let mut parent = BlockBuilder::new("parent");
        if registered {
            parent.clock_port("clk").unwrap();
        }
        let child = package.get_block("child").unwrap();
        let instance = if external {
            parent.instantiate_extern_block("child_instance", child, "rtl_register")
        } else {
            parent.instantiate("child_instance", child)
        }
        .unwrap();
        let output = parent.instantiation_output(instance, "result").unwrap();
        parent
            .instantiation_input(instance, "data", output)
            .unwrap();
        parent.output_port("result", output).unwrap();
        let before = package.to_string();
        let built = parent.build_into_package(&mut package);
        if registered {
            built.unwrap();
            package.set_top_block("parent").unwrap();
            if external {
                assert_pir_package(&package);
                let text = package.to_string();
                let parsed = Parser::new(&text).parse_and_validate_package().unwrap();
                let instance = &parsed.get_top_block().unwrap().instantiations[0];
                assert_eq!(instance.block, "child");
                assert_eq!(
                    instance.kind,
                    InstantiationKind::BehavioralExternBlock {
                        module_name: "rtl_register".to_string(),
                        parameters: BTreeMap::new(),
                        input_casts: BTreeMap::new(),
                    }
                );
            } else {
                assert_standard_package(&package);
            }
        } else {
            assert!(built.is_err());
            assert_eq!(package.to_string(), before);
        }
    }
}

#[test]
fn large_child_prefix_dependencies_finalize_without_per_node_transitive_sets() {
    const INPUT_COUNT: usize = 4096;

    let mut child = BlockBuilder::new("prefix_child");
    let first = child.input_port("input_0", Type::Bits(1)).unwrap();
    let mut prefix = first;
    for index in 1..INPUT_COUNT {
        let input = child
            .input_port(&format!("input_{index}"), Type::Bits(1))
            .unwrap();
        prefix = child.xor(prefix, input).unwrap();
    }
    child.output_port("first", first).unwrap();
    child.output_port("parity", prefix).unwrap();
    let mut package = child.build_package("prefix_dependencies").unwrap();

    let mut parent = BlockBuilder::new("parent");
    let instance = parent
        .instantiate("child", package.get_block("prefix_child").unwrap())
        .unwrap();
    for index in 0..INPUT_COUNT {
        let name = format!("input_{index}");
        let input = parent.input_port(&name, Type::Bits(1)).unwrap();
        parent.instantiation_input(instance, &name, input).unwrap();
    }
    for name in ["first", "parity"] {
        let output = parent.instantiation_output(instance, name).unwrap();
        parent.output_port(name, output).unwrap();
    }

    // Each XOR prefix reaches one more input. Retaining a transitive input set
    // for every node would use quadratic space despite this linear-size graph.
    parent.build_into_package(&mut package).unwrap();
    let parent = package.get_block("parent").unwrap();
    assert_eq!(parent.input_ports().count(), INPUT_COUNT);
    assert_eq!(parent.output_ports().count(), 2);
    assert_eq!(parent.instantiations.len(), 1);
    assert_eq!(
        package
            .get_block("prefix_child")
            .unwrap()
            .input_ports()
            .count(),
        INPUT_COUNT
    );
}

#[test]
fn clocked_instances_require_a_parent_clock_but_not_the_same_clock_name() {
    let mut child = BlockBuilder::new("registered_child");
    child.clock_port("child_clk").unwrap();
    let data = child.input_port("data", Type::Bits(8)).unwrap();
    let state = child.register("state", Type::Bits(8), None).unwrap();
    let current = child.register_read(state).unwrap();
    child
        .register_write(state, data, RegisterWriteOptions::default())
        .unwrap();
    child.output_port("result", current).unwrap();
    let package = child.build_package("clocks").unwrap();
    for clock in [None, Some("parent_clk")] {
        let mut package = package.clone();
        let mut parent = BlockBuilder::new("parent");
        if let Some(clock) = clock {
            parent.clock_port(clock).unwrap();
        }
        let data = parent.input_port("data", Type::Bits(8)).unwrap();
        let instance = parent
            .instantiate("child", package.get_block("registered_child").unwrap())
            .unwrap();
        parent.instantiation_input(instance, "data", data).unwrap();
        let current = parent.instantiation_output(instance, "result").unwrap();
        parent.output_port("result", current).unwrap();
        let before = package.to_string();
        let result = parent.build_into_package(&mut package);
        if clock.is_some() {
            result.unwrap();
            assert_eq!(
                package.get_block("parent").unwrap().clock_port_name(),
                clock
            );
            assert_standard_package(&package);
        } else {
            assert_eq!(
                result.unwrap_err(),
                BuilderError::InvalidOperation(
                    "instance `child` of block `registered_child` requires clock port \
                     `child_clk`, but parent block `parent` has no clock"
                        .into()
                )
            );
            assert_eq!(package.to_string(), before);
        }
    }
}

#[test]
fn port_annotations_are_checked_without_changing_external_names() {
    let mut builder = BlockBuilder::new("annotations");
    let input = builder.input_port("data", Type::Bits(8)).unwrap();
    let body = builder.not(input).unwrap();
    let output = builder.output_port("result", body).unwrap();
    builder.set_name(input, "input_alias").unwrap();
    builder.set_name(output, "output_alias").unwrap();
    builder.set_port_sv_type(input, Some("input_t")).unwrap();
    builder
        .set_port_sv_type(output, Some("discarded_t"))
        .unwrap();
    builder.set_port_sv_type(output, None).unwrap();
    assert_rejected(&mut builder, |builder| {
        builder.set_port_sv_type(body, Some("invalid_t"))
    });
    assert_rejected(&mut builder, |builder| {
        builder.set_port_sv_type(foreign_value(), None)
    });
    let package = builder.build_package("annotations").unwrap();
    assert_standard_package(&package);
    let block = package.get_top_block().unwrap();
    let input = block.get_input_port("data").unwrap();
    let output = block.get_output_port("result").unwrap();
    assert_eq!(block.get_node(input).name.as_deref(), Some("input_alias"));
    assert_eq!(block.get_node(output).name.as_deref(), Some("output_alias"));
    assert_eq!(
        block.get_node(input).payload,
        NodePayload::InputPort {
            name: "data".to_string(),
            sv_type: Some("input_t".to_string())
        }
    );
    assert!(
        matches!(&block.get_node(output).payload, NodePayload::OutputPort { name, sv_type: None, .. } if name == "result")
    );
}

#[test]
fn stage_keyword_is_rejected_without_poisoning_block_resources() {
    assert!(BlockBuilder::new("stage").build().is_err());
    let leaf = leaf_block();
    let mut builder = BlockBuilder::new("parent");
    let input = builder.input_port("data", Type::Bits(8)).unwrap();
    assert_rejected(&mut builder, |builder| {
        builder.input_port("stage", Type::Bits(8))
    });
    assert_rejected(&mut builder, |builder| builder.output_port("stage", input));
    assert_rejected(&mut builder, |builder| builder.clock_port("stage"));
    assert_rejected(&mut builder, |builder| {
        builder.register("stage", Type::Bits(8), None)
    });
    assert_rejected(&mut builder, |builder| builder.instantiate("stage", &leaf));
    assert_rejected(&mut builder, |builder| builder.set_name(input, "stage"));
    let instance = builder.instantiate("child", &leaf).unwrap();
    builder.instantiation_input(instance, "x", input).unwrap();
    let output = builder.instantiation_output(instance, "y").unwrap();
    builder.output_port("result", output).unwrap();
    let mut package = Package {
        name: "keywords".to_string(),
        file_table: xlsynth_pir::ir::FileTable::new(),
        members: vec![PackageMember::Block(leaf)],
        top: None,
    };
    let maximum = package_max_emitted_node_id(&package);
    builder.build_into_package(&mut package).unwrap();
    assert_standard_package(&package);
    assert_eq!(
        package
            .get_block("parent")
            .unwrap()
            .nodes
            .iter()
            .skip(1)
            .map(|node| node.text_id)
            .collect::<Vec<_>>(),
        (1..=4).map(|id| id + maximum).collect::<Vec<_>>()
    );
}

#[test]
fn opaque_builder_preserves_named_parameter_overrides() {
    let mut builder = BlockBuilder::new("wrapper");
    for (name, value) in [("bad-name", "42"), ("WIDTH", " ")] {
        assert!(
            builder
                .instantiate_opaque_extern_block_with_parameters(
                    "u",
                    "external_cell",
                    Vec::new(),
                    BTreeMap::from([(name.to_string(), value.to_string())]),
                )
                .is_err()
        );
    }
    let parameters = BTreeMap::from([("WIDTH".to_string(), "16".to_string())]);
    builder
        .instantiate_opaque_extern_block_with_parameters(
            "u",
            "external_cell",
            Vec::new(),
            parameters.clone(),
        )
        .unwrap();
    let package = builder.build_package("opaque").unwrap();
    let text = package.to_string();
    let parsed = Parser::new(&text).parse_and_verify_package().unwrap();
    assert_eq!(
        parsed.get_top_block().unwrap().instantiations[0].kind,
        InstantiationKind::OpaqueExternBlock {
            ports: Vec::new(),
            parameters,
            input_casts: BTreeMap::new(),
        }
    );
}

#[test]
fn builder_records_input_casts_for_both_external_block_kinds() {
    let model = leaf_block();
    let mut package = Package {
        name: "extern_casts".to_string(),
        file_table: xlsynth_pir::ir::FileTable::new(),
        members: vec![PackageMember::Block(model.clone())],
        top: None,
    };
    let mut builder = BlockBuilder::new("wrapper");
    let behavioral = builder
        .instantiate_extern_block("behavioral", &model, "model_rtl")
        .unwrap();
    let opaque = builder
        .instantiate_opaque_extern_block(
            "opaque",
            "opaque_rtl",
            [
                ("x", OpaqueExternPortKind::Input(Type::Bits(8))),
                ("y", OpaqueExternPortKind::Output(Type::Bits(8))),
            ]
            .into_iter()
            .map(|(name, kind)| OpaqueExternPort {
                name: name.to_string(),
                kind,
            })
            .collect(),
        )
        .unwrap();

    let mut other = BlockBuilder::new("other");
    let internal = other.instantiate("internal", &model).unwrap();
    assert_eq!(
        builder.set_instantiation_input_cast(internal, "x", "mode_t"),
        Err(BuilderError::ForeignInstantiation)
    );
    assert!(
        other
            .set_instantiation_input_cast(internal, "x", "mode_t")
            .is_err()
    );

    let value = builder.input_port("value", Type::Bits(8)).unwrap();
    for (instance, output_name, cast) in [
        (behavioral, "modeled_result", "mode_t"),
        (opaque, "opaque_result", "pkg::mode_t"),
    ] {
        assert!(
            builder
                .set_instantiation_input_cast(instance, "y", cast)
                .is_err()
        );
        assert!(
            builder
                .set_instantiation_input_cast(instance, "x", "pkg::")
                .is_err()
        );
        builder
            .set_instantiation_input_cast(instance, "x", cast)
            .unwrap();
        assert!(
            builder
                .set_instantiation_input_cast(instance, "x", "other_t")
                .is_err()
        );
        builder.instantiation_input(instance, "x", value).unwrap();
        let result = builder.instantiation_output(instance, "y").unwrap();
        builder.output_port(output_name, result).unwrap();
    }

    builder.build_into_package(&mut package).unwrap();
    package.set_top_block("wrapper").unwrap();
    assert_pir_package(&package);
    let emitted = package.to_string();
    let parsed = Parser::new(&emitted).parse_and_verify_package().unwrap();
    let block = parsed.get_top_block().unwrap();
    for (instance, cast) in block.instantiations.iter().zip(["mode_t", "pkg::mode_t"]) {
        let input_casts = match &instance.kind {
            InstantiationKind::BehavioralExternBlock { input_casts, .. }
            | InstantiationKind::OpaqueExternBlock { input_casts, .. } => input_casts,
            unexpected => panic!("expected external block instance, got {unexpected:?}"),
        };
        assert_eq!(
            input_casts,
            &BTreeMap::from([("x".to_string(), cast.to_string())])
        );
    }
}

#[test]
fn opaque_builder_connects_typed_pins_without_an_executable_child() {
    let mut builder = BlockBuilder::new("wrapper");
    let bad_interface = vec![
        OpaqueExternPort {
            name: "same".to_string(),
            kind: OpaqueExternPortKind::Input(Type::Bits(1)),
        },
        OpaqueExternPort {
            name: "same".to_string(),
            kind: OpaqueExternPortKind::Output(Type::Bits(1)),
        },
    ];
    assert_eq!(
        builder.instantiate_opaque_extern_block("u", "external_cell", bad_interface),
        Err(BuilderError::InvalidOperation(
            "duplicate opaque extern port 'same'".to_string()
        ))
    );
    let ports = [
        ("clk_i", OpaqueExternPortKind::Clock),
        ("data", OpaqueExternPortKind::Input(Type::Bits(1))),
        ("result", OpaqueExternPortKind::Output(Type::Bits(1))),
        ("left", OpaqueExternPortKind::Inout(Type::Bits(1))),
        ("right", OpaqueExternPortKind::Inout(Type::Bits(1))),
    ]
    .into_iter()
    .map(|(name, kind)| OpaqueExternPort {
        name: name.to_string(),
        kind,
    })
    .collect();
    let instance = builder
        .instantiate_opaque_extern_block("u", "external_cell", ports)
        .unwrap();
    builder.clock_port("clk").unwrap();
    let result = builder.instantiation_output(instance, "result").unwrap();
    assert_eq!(builder.get_type(result).unwrap(), &Type::Bits(1));
    builder
        .instantiation_input(instance, "data", result)
        .unwrap();
    builder.output_port("observed", result).unwrap();

    let left = builder
        .declare_inout_net("left_net", Type::Bits(1))
        .unwrap();
    let right = builder
        .declare_inout_net("right_net", Type::Bits(1))
        .unwrap();
    builder.bind_inout_net(instance, "left", left).unwrap();
    builder.bind_inout_net(instance, "right", right).unwrap();
    // No connection is inferred between the two opaque pins.
    let read = builder.ext_inout_read(right).unwrap();
    builder.ext_inout_drive(left, read, result).unwrap();

    let package = builder.build_package("opaque").unwrap();
    assert_eq!(package.members.len(), 1);
    assert_pir_package(&package);
}

#[test]
fn inout_builder_preserves_aggregate_ports_and_rejects_invalid_connections() {
    let ty = Type::Tuple(vec![Box::new(Type::Bits(128)), Box::new(Type::Bits(3))]);
    let mut cell = BlockBuilder::new("cell");
    let contact = cell.declare_inout_net("contact", ty.clone()).unwrap();
    let pin = cell.ext_inout_port("pad", ty.clone(), contact).unwrap();
    cell.set_port_sv_type(pin, Some("pkg::pad_t")).unwrap();
    let sense = cell.ext_inout_read(contact).unwrap();
    cell.output_port("observed", sense).unwrap();
    let mut package = cell.build_package("pads").unwrap();
    let child = package.get_block("cell").unwrap();
    let port = child.get_inout_port("pad").unwrap();
    assert_eq!(child.port_type(port), &ty);
    assert_eq!(child.get_node_ty(port), &Type::nil());
    assert!(
        matches!(&child.get_node(port).payload, NodePayload::ExtInoutPort { sv_type: Some(sv), .. } if sv == "pkg::pad_t")
    );

    let mut parent = BlockBuilder::new("parent");
    let data = parent.input_port("data", ty.clone()).unwrap();
    let oe = parent.input_port("oe", Type::Bits(1)).unwrap();
    let bus = parent.declare_inout_net("bus", ty.clone()).unwrap();
    assert!(parent.ext_inout_port("io", ty.clone(), contact).is_err());
    assert!(parent.ext_inout_port("io", Type::Bits(131), bus).is_err());
    parent.ext_inout_port("io", ty, bus).unwrap();
    assert!(parent.ext_inout_drive(bus, data, data).is_err());
    assert!(parent.ext_inout_drive(bus, oe, oe).is_err());
    parent.ext_inout_drive(bus, data, oe).unwrap();
    assert!(parent.ext_inout_drive(bus, data, oe).is_err());
    let instance = parent.instantiate("u", child).unwrap();
    let observed = parent.instantiation_output(instance, "observed").unwrap();
    parent.output_port("rx", observed).unwrap();
    assert!(parent.bind_inout_net(instance, "pad", contact).is_err());
    parent.bind_inout_net(instance, "pad", bus).unwrap();
    assert!(parent.bind_inout_net(instance, "pad", bus).is_err());
    parent.build_into_package(&mut package).unwrap();
    assert_pir_package(&package);
}

#[test]
fn open_inout_keeps_its_interface_and_is_rejected_by_two_state_backends() {
    let mut leaf = BlockBuilder::new("leaf");
    let ty = Type::new_array(Type::Bits(8), 2);
    let pin = leaf.declare_inout_net("pin", ty.clone()).unwrap();
    let open = leaf.ext_inout_port("pad", ty.clone(), pin).unwrap();
    leaf.set_port_sv_type(open, Some("pkg::lanes")).unwrap();
    let mut package = leaf.build_package("pins").unwrap();
    let child = package.get_block("leaf").unwrap();
    assert_eq!(child.inout_nets.len(), 1);
    assert!(package.uses_pir_extensions());
    let port = child.get_inout_port("pad").unwrap();
    assert_eq!(child.port_type(port), &ty);
    assert!(
        matches!(&child.get_node(port).payload, NodePayload::ExtInoutPort { net, sv_type: Some(sv), .. } if net == &"pin".to_string().into() && sv == "pkg::lanes")
    );
    assert_pir_package(&package);
    let mut parent = BlockBuilder::new("parent");
    let instance = parent.instantiate("u", child).unwrap();
    let private = parent.declare_inout_net("bus", ty).unwrap();
    parent.bind_inout_net(instance, "pad", private).unwrap();
    parent.build_into_package(&mut package).unwrap();
    for name in ["leaf", "parent"] {
        let error = BlockEvaluator::prepare(&package, name)
            .err()
            .expect("inout evaluation");
        assert!(error.to_string().contains("inout"), "{error}");
        let error = combinational_block_to_fn(package.get_block(name).unwrap()).unwrap_err();
        assert!(error.contains("inout"), "{error}");
        let error = lower_block_transition(&package, name)
            .err()
            .expect("inout transition projection");
        assert!(error.contains("inout"), "{error}");
    }
    for mode in [IrFormat::XLS_COMPATIBLE, IrFormat::XLS_COMPATIBLE_WITH_FFI] {
        let error = package.emit_ir(mode).unwrap_err();
        assert!(error.to_string().contains("inout"), "{error}");
    }
}

#[test]
fn inout_net_builder_shares_private_wires_and_preserves_public_aliases() {
    let mut leaf = BlockBuilder::new("leaf");
    let ty = Type::Bits(8);
    let pin = leaf.declare_inout_net("pin", ty.clone()).unwrap();
    leaf.ext_inout_port("a", ty.clone(), pin).unwrap();
    assert!(leaf.ext_inout_port("a", ty.clone(), pin).is_err());
    leaf.ext_inout_port("b", ty.clone(), pin).unwrap();
    let mut package = leaf.build_package("nets").unwrap();
    let child = package.get_block("leaf").unwrap();
    assert_eq!(
        child
            .inout_ports()
            .map(|port| child.port_name(port))
            .collect::<Vec<_>>(),
        ["a", "b"]
    );
    let mut builder = BlockBuilder::new("host");
    let data = builder.input_port("bus", ty.clone()).unwrap();
    let oe = builder.input_port("oe", Type::Bits(1)).unwrap();
    let bus = builder.declare_inout_net("bus", ty.clone()).unwrap();
    assert!(builder.declare_inout_net("bus", ty.clone()).is_err());
    let spare = builder.declare_inout_net("spare", ty.clone()).unwrap();
    builder.ext_inout_port("external", ty, spare).unwrap();
    for name in ["left", "right"] {
        let instance = builder.instantiate(name, child).unwrap();
        builder.bind_inout_net(instance, "a", bus).unwrap();
        builder.bind_inout_net(instance, "b", spare).unwrap();
    }
    builder.ext_inout_drive(bus, data, oe).unwrap();
    let read = builder.ext_inout_read(spare).unwrap();
    builder.output_port("sample", read).unwrap();
    builder.build_into_package(&mut package).unwrap();
    assert_pir_package(&package);
}

#[test]
fn unobserved_private_net_read_is_unsupported_even_without_public_ports() {
    let mut builder = BlockBuilder::new("probe");
    let bus = builder.declare_inout_net("bus", Type::Bits(8)).unwrap();
    builder.ext_inout_read(bus).unwrap();
    let package = builder.build_package("pins").unwrap();
    assert!(package.uses_pir_extensions());
    let block = package.get_block("probe").unwrap();
    assert!(block.ports.is_empty());
    let diagnostic = "ext_inout_net 'bus' in 'probe'";
    let error = BlockEvaluator::prepare(&package, "probe")
        .err()
        .expect("private net evaluation");
    assert!(error.to_string().contains(diagnostic), "{error}");
    assert!(
        combinational_block_to_fn(block)
            .unwrap_err()
            .contains(diagnostic)
    );
    let transition_error = lower_block_transition(&package, &block.name)
        .err()
        .expect("transition projection must reject a private net");
    assert!(transition_error.contains(diagnostic), "{transition_error}");
    for mode in [IrFormat::XLS_COMPATIBLE, IrFormat::XLS_COMPATIBLE_WITH_FFI] {
        assert!(
            package
                .emit_ir(mode)
                .unwrap_err()
                .to_string()
                .contains(diagnostic)
        );
    }
}
