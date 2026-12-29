// SPDX-License-Identifier: Apache-2.0

use xlsynth_test_helpers::rtl_sim::Bindings;
use xlsynth_vastly::{
    CompiledComboModule, LogicBit, Value4, compile_combo_module, eval_combo, plan_combo_eval,
};

/// Drive every input and check the specified outputs at their declared widths.
/// Return the compiled module so callers can reuse its interface.
pub fn check_combinational_rtl_with_vastly(
    source: &str,
    cases: &[(Bindings, Bindings)],
) -> CompiledComboModule {
    let module = compile_combo_module(source).unwrap_or_else(|e| panic!("{e:?}\n{source}"));
    let plan = plan_combo_eval(&module).unwrap_or_else(|e| panic!("{e:?}\n{source}"));
    assert!(!cases.is_empty(), "at least one test vector");
    for (inputs, expected) in cases {
        assert!(!expected.is_empty(), "at least one expected output");
        assert_eq!(
            inputs.len(),
            module.input_ports.len(),
            "input count\n{source}"
        );
        let env = module
            .input_ports
            .iter()
            .map(|port| {
                let name = &port.name;
                let value = inputs
                    .get(name)
                    .unwrap_or_else(|| panic!("missing input {name}\n{source}"));
                assert_eq!(
                    value.width(),
                    port.width as usize,
                    "input {name} width\n{source}"
                );
                let bits = value
                    .to_bit_string_msb_first()
                    .bytes()
                    .rev()
                    .map(|bit| match bit {
                        b'0' => LogicBit::Zero,
                        b'1' => LogicBit::One,
                        b'x' => LogicBit::X,
                        b'z' => LogicBit::Z,
                        _ => unreachable!("validated four-state bit"),
                    })
                    .collect();
                (
                    name.clone(),
                    Value4::new(port.width, module.decls[name].signedness, bits),
                )
            })
            .collect();
        let actual = eval_combo(&module, &plan, &env).unwrap_or_else(|e| panic!("{e:?}\n{source}"));
        for (name, value) in expected {
            let port = module
                .output_ports
                .iter()
                .find(|port| &port.name == name)
                .unwrap_or_else(|| panic!("unknown output {name}\n{source}"));
            assert_eq!(
                value.width(),
                port.width as usize,
                "output {name} width\n{source}"
            );
            assert_eq!(
                actual[name].to_bit_string_msb_first(),
                value.to_bit_string_msb_first(),
                "Vastly output {name}, inputs {inputs:?}\n{source}"
            );
        }
    }
    module
}
