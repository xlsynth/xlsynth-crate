// SPDX-License-Identifier: Apache-2.0

use xlsynth_pir::BuilderError;
use xlsynth_pir::block_cycles::verify_block_combinational_cycles;
use xlsynth_pir::ir::{Block, Package};

use crate::BlockCodegenError;

/// Checks the selected hierarchy and reports cycles using codegen's node names.
pub(crate) fn verify_hierarchy(package: &Package, top: &Block) -> Result<(), BlockCodegenError> {
    verify_block_combinational_cycles(top, package).map_err(|error| {
        if let BuilderError::CombinationalCycle { block, steps } = &error {
            let witness = steps.iter().find(|step| step.connection.is_some()).or(steps.first());
            if let Some(step) = witness
                && let Some(node) = package.get_block(block).and_then(|block| {
                    block.nodes.iter().find(|node| node.text_id == step.node_id)
                })
            {
                let name = node.name.clone().unwrap_or_else(|| {
                    format!("{}.{}", node.payload.get_operator(), node.text_id)
                });
                return BlockCodegenError::InvalidBlock(format!(
                    "block `{block}` contains a combinational cycle through its block hierarchy at node `{name}`"
                ));
            }
        }
        BlockCodegenError::InvalidBlock(error.to_string())
    })
}

#[cfg(test)]
mod tests {
    use xlsynth_pir::ir::Package;
    use xlsynth_pir::ir_parser::Parser;

    use super::verify_hierarchy;
    use crate::{BlockCodegenError, BlockCodegenOptions, emit_system_verilog};

    /// Parses public synthetic IR and preserves dependency-before-parent order.
    fn parse_blocks(source: &str) -> Package {
        Parser::new(source)
            .parse_and_verify_package()
            .unwrap_or_else(|error| panic!("invalid public test package:\n{source}\n{error}"))
    }

    #[test]
    fn direct_child_feedback_is_rejected_for_internal_and_external_blocks() {
        let source = r#"package public_direct_cycle

block passthrough(value: bits[8], result: bits[8]) {
  value: bits[8] = input_port(name=value, id=1)
  result: () = output_port(value, name=result, id=2)
}

top block feedback(result: bits[8]) {
  instantiation component(block=passthrough, kind=block)
  fed: bits[8] = instantiation_output(instantiation=component, port_name=result, id=3)
  connected: () = instantiation_input(fed, instantiation=component, port_name=value, id=4)
  result: () = output_port(fed, name=result, id=5)
}
"#;
        let external = source.replace(
            "kind=block",
            "module_name=external_rtl, kind=behavioral_extern_block",
        );
        for source in [source, external.as_str()] {
            let package = parse_blocks(source);
            assert!(matches!(
                verify_hierarchy(&package, package.get_top_block().unwrap()),
                Err(BlockCodegenError::InvalidBlock(message))
                    if message.contains("block `feedback` contains a combinational cycle")
            ));
        }
    }

    #[test]
    fn nested_child_feedback_is_rejected_transitively() {
        let package = parse_blocks(
            r#"package public_nested_cycle

block inner(value: bits[8], result: bits[8]) {
  value: bits[8] = input_port(name=value, id=1)
  result: () = output_port(value, name=result, id=2)
}

block middle(value: bits[8], result: bits[8]) {
  instantiation nested(block=inner, kind=block)
  value: bits[8] = input_port(name=value, id=3)
  connected: () = instantiation_input(value, instantiation=nested, port_name=value, id=4)
  received: bits[8] = instantiation_output(instantiation=nested, port_name=result, id=5)
  result: () = output_port(received, name=result, id=6)
}

top block feedback(result: bits[8]) {
  instantiation component(block=middle, kind=block)
  fed: bits[8] = instantiation_output(instantiation=component, port_name=result, id=7)
  connected: () = instantiation_input(fed, instantiation=component, port_name=value, id=8)
  result: () = output_port(fed, name=result, id=9)
}
"#,
        );

        assert!(matches!(
            verify_hierarchy(&package, package.get_top_block().unwrap()),
            Err(BlockCodegenError::InvalidBlock(message))
                if message.contains("block `feedback` contains a combinational cycle")
        ));
    }

    #[test]
    fn registered_child_legally_breaks_the_feedback_path() {
        let package = parse_blocks(
            r#"package public_registered_feedback

block delayed(clk: clock, value: bits[8], result: bits[8]) {
  reg state(bits[8])
  value: bits[8] = input_port(name=value, id=1)
  stored: bits[8] = register_read(register=state, id=2)
  update: () = register_write(value, register=state, id=3)
  result: () = output_port(stored, name=result, id=4)
}

top block feedback(clk: clock, result: bits[8]) {
  instantiation component(block=delayed, kind=block)
  fed: bits[8] = instantiation_output(instantiation=component, port_name=result, id=5)
  connected: () = instantiation_input(fed, instantiation=component, port_name=value, id=6)
  result: () = output_port(fed, name=result, id=7)
}
"#,
        );

        assert_eq!(
            verify_hierarchy(&package, package.get_top_block().unwrap()),
            Ok(())
        );
    }

    #[test]
    fn unrelated_child_input_and_output_do_not_create_false_feedback() {
        let source = r#"package public_independent_ports

block independent(left: bits[8], right: bits[8], first: bits[8], second: bits[8]) {
  left: bits[8] = input_port(name=left, id=1)
  right: bits[8] = input_port(name=right, id=2)
  pair: (bits[8], bits[8]) = tuple(left, right, id=11)
  first_field: bits[8] = tuple_index(pair, index=0, id=12)
  second_field: bits[8] = tuple_index(pair, index=1, id=13)
  first: () = output_port(first_field, name=first, id=3)
  second: () = output_port(second_field, name=second, id=4)
}

top block connected(value: bits[8], result: bits[8]) {
  instantiation component(block=independent, kind=block)
  value: bits[8] = input_port(name=value, id=5)
  first_value: bits[8] = instantiation_output(instantiation=component, port_name=first, id=6)
  second_value: bits[8] = instantiation_output(instantiation=component, port_name=second, id=7)
  connected_left: () = instantiation_input(second_value, instantiation=component, port_name=left, id=8)
  connected_right: () = instantiation_input(value, instantiation=component, port_name=right, id=9)
  result: () = output_port(first_value, name=result, id=10)
}
"#;
        let package = parse_blocks(source);
        let options = BlockCodegenOptions::default();
        emit_system_verilog(&package, &options).unwrap();
        let cyclic =
            parse_blocks(&source.replace("tuple_index(pair, index=1", "tuple_index(pair, index=0"));
        assert!(matches!(
            emit_system_verilog(&cyclic, &options),
            Err(BlockCodegenError::InvalidBlock(message))
                if message.contains("block `connected` contains a combinational cycle")
        ));
    }

    #[test]
    fn registered_output_breaks_feedback_even_with_a_combinational_sibling() {
        let package = parse_blocks(
            r#"package public_mixed_output_feedback

block mixed(clk: clock, value: bits[8], direct: bits[8], delayed: bits[8]) {
  reg state(bits[8])
  value: bits[8] = input_port(name=value, id=1)
  stored: bits[8] = register_read(register=state, id=2)
  update: () = register_write(value, register=state, id=3)
  direct: () = output_port(value, name=direct, id=4)
  delayed: () = output_port(stored, name=delayed, id=5)
}

top block feedback(clk: clock, direct: bits[8], delayed: bits[8]) {
  instantiation component(block=mixed, kind=block)
  direct_value: bits[8] = instantiation_output(instantiation=component, port_name=direct, id=6)
  delayed_value: bits[8] = instantiation_output(instantiation=component, port_name=delayed, id=7)
  connected: () = instantiation_input(delayed_value, instantiation=component, port_name=value, id=8)
  direct: () = output_port(direct_value, name=direct, id=9)
  delayed: () = output_port(delayed_value, name=delayed, id=10)
}
"#,
        );

        assert_eq!(
            verify_hierarchy(&package, package.get_top_block().unwrap()),
            Ok(())
        );
    }

    #[test]
    fn combinational_output_remains_cyclic_with_a_registered_sibling() {
        let package = parse_blocks(
            r#"package public_mixed_output_cycle

block mixed(clk: clock, value: bits[8], direct: bits[8], delayed: bits[8]) {
  reg state(bits[8])
  value: bits[8] = input_port(name=value, id=1)
  stored: bits[8] = register_read(register=state, id=2)
  update: () = register_write(value, register=state, id=3)
  direct: () = output_port(value, name=direct, id=4)
  delayed: () = output_port(stored, name=delayed, id=5)
}

top block feedback(clk: clock, direct: bits[8], delayed: bits[8]) {
  instantiation component(block=mixed, kind=block)
  direct_value: bits[8] = instantiation_output(instantiation=component, port_name=direct, id=6)
  delayed_value: bits[8] = instantiation_output(instantiation=component, port_name=delayed, id=7)
  connected: () = instantiation_input(direct_value, instantiation=component, port_name=value, id=8)
  direct: () = output_port(direct_value, name=direct, id=9)
  delayed: () = output_port(delayed_value, name=delayed, id=10)
}
"#,
        );

        assert!(matches!(
            verify_hierarchy(&package, package.get_top_block().unwrap()),
            Err(BlockCodegenError::InvalidBlock(message))
                if message.contains("block `feedback` contains a combinational cycle")
        ));
    }

    #[test]
    fn forwarded_clock_reset_and_zero_width_ports_preserve_registered_feedback() {
        let package = parse_blocks(
            r#"package public_empty_reset_feedback

block delayed(clk: clock, rst: bits[1], empty: bits[0], value: bits[8], empty_result: bits[0], result: bits[8]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  reg state(bits[8], reset_value=0)
  rst: bits[1] = input_port(name=rst, id=1)
  empty: bits[0] = input_port(name=empty, id=2)
  value: bits[8] = input_port(name=value, id=3)
  stored: bits[8] = register_read(register=state, id=4)
  update: () = register_write(value, register=state, reset=rst, id=5)
  empty_result: () = output_port(empty, name=empty_result, id=6)
  result: () = output_port(stored, name=result, id=7)
}

top block feedback(clk: clock, rst: bits[1], empty: bits[0], empty_result: bits[0], result: bits[8]) {
  instantiation component(block=delayed, kind=block)
  rst: bits[1] = input_port(name=rst, id=8)
  empty: bits[0] = input_port(name=empty, id=9)
  fed: bits[8] = instantiation_output(instantiation=component, port_name=result, id=10)
  empty_value: bits[0] = instantiation_output(instantiation=component, port_name=empty_result, id=11)
  reset_connected: () = instantiation_input(rst, instantiation=component, port_name=rst, id=12)
  empty_connected: () = instantiation_input(empty, instantiation=component, port_name=empty, id=13)
  value_connected: () = instantiation_input(fed, instantiation=component, port_name=value, id=14)
  empty_result: () = output_port(empty_value, name=empty_result, id=15)
  result: () = output_port(fed, name=result, id=16)
}
"#,
        );

        assert_eq!(
            verify_hierarchy(&package, package.get_top_block().unwrap()),
            Ok(())
        );
    }

    #[test]
    fn opaque_external_block_is_a_cycle_check_boundary() {
        let package = parse_blocks(
            r#"package opaque_feedback

top block feedback(result: bits[8]) {
  instantiation u(module_name=external_cell, ports={data:input bits[8], out:output bits[8]}, kind=opaque_extern_block)
  received: bits[8] = instantiation_output(instantiation=u, port_name=out, id=1)
  connected: () = instantiation_input(received, instantiation=u, port_name=data, id=2)
  result: () = output_port(received, name=result, id=3)
}
"#,
        );

        assert_eq!(
            verify_hierarchy(&package, package.get_top_block().unwrap()),
            Ok(())
        );
    }

    #[test]
    fn foreign_instances_remain_opaque_to_cycle_verification() {
        let package = parse_blocks(
            r#"package public_external_feedback

#[ffi_proto("""code_template: "external_cell {fn} (.value({value}), .result({return}));"
""")]
fn external_identity(value: bits[8] id=1) -> bits[8] {
  ret value: bits[8] = param(name=value, id=1)
}

top block feedback(result: bits[8]) {
  instantiation component(foreign_function=external_identity, kind=extern)
  fed: bits[8] = instantiation_output(instantiation=component, port_name=return, id=2)
  connected: () = instantiation_input(fed, instantiation=component, port_name=value, id=3)
  result: () = output_port(fed, name=result, id=4)
}
"#,
        );

        assert_eq!(
            verify_hierarchy(&package, package.get_top_block().unwrap()),
            Ok(())
        );
    }
}
