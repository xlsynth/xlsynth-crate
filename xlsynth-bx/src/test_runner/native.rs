// SPDX-License-Identifier: Apache-2.0

//! Clock and sample a procedural BX test using a persistent Cranelift
//! continuation.

use std::collections::{BTreeMap, HashMap};

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvalError, RegisterInit};
use xlsynth_pir::ir::{Block, NodePayload, Package, Register};
use xlsynth_pir::ir_value_utils::zero_ir_value_for_type;
use xlsynth_pir_compiler::ExecutionOptions;
use xlsynth_pir_compiler::block::{BlockContinuation, CompiledBlock, CompiledBlockError};

use super::backends::ConcreteCircuit;
use super::trial_hierarchy::check_layout;
use super::{ClockedHarness, Observed};
use super::{ExecutionError, ir_assertion_diagnostic};

/// Compile the selected test hierarchy, leaving unsupported PIR to the
/// interpreter. Invalid layouts, invalid programs and JIT failures remain
/// errors.
pub(super) fn compile(
    package: &Package,
    top: &str,
    allow_fallback: bool,
) -> Result<Option<CompiledBlock>, String> {
    for member in &package.members {
        for node in &member.graph().nodes {
            crate::typed::check_value_materialization(&node.ty)?;
        }
    }
    match CompiledBlock::compile(package, top) {
        Ok(compiled) => Ok(Some(compiled)),
        Err(CompiledBlockError::Compiler(error)) if allow_fallback && error.is_unsupported() => {
            Ok(None)
        }
        Err(error) => Err(error.to_string()),
    }
}

/// A settle supplies both the current outputs and the pending register writes.
/// They remain valid until a changed drive, a clock edge or a trial restore.
pub(super) struct NativeSimulation<'a> {
    compiled: &'a CompiledBlock,
    continuation: BlockContinuation<'a>,
    ports: HashMap<&'a str, usize>,
    inputs: Vec<IrValue>,
    literal_outputs: Vec<Option<&'a IrValue>>,
    block: &'a Block,
    registers: &'a [Register],
    settled: bool,
    /// Calls requesting evaluation. The compiler may elide an idle tick.
    #[cfg(test)]
    evaluation_requests: usize,
}

impl<'a> NativeSimulation<'a> {
    pub(super) fn new(
        compiled: &'a CompiledBlock,
        block: &'a Block,
        registers: &'a [Register],
    ) -> Result<Self, String> {
        check_layout(registers, compiled.registers().iter().map(|r| &r.ty))?;
        let continuation = compiled
            .new_continuation_with_options(RegisterInit::AllZeros, ExecutionOptions::default())
            .map_err(|e| e.to_string())?;
        Ok(Self {
            compiled,
            continuation,
            ports: compiled
                .inputs()
                .iter()
                .enumerate()
                .map(|(i, p)| (p.name.as_str(), i))
                .collect(),
            inputs: compiled
                .inputs()
                .iter()
                .map(|p| zero_ir_value_for_type(&p.ty))
                .collect(),
            // Use the final PIR drivers in declaration order, just as the
            // compiled block does. Lowering can replace placeholder literals
            // with predicates for procedural assertions.
            literal_outputs: block
                .output_ports()
                .map(
                    |port| match &block.get_node(block.output_value(port)).payload {
                        NodePayload::Literal(value) => Some(value),
                        _ => None,
                    },
                )
                .collect(),
            block,
            registers,
            settled: false,
            #[cfg(test)]
            evaluation_requests: 0,
        })
    }
}

impl ConcreteCircuit for NativeSimulation<'_> {
    /// Reuse the JIT and native buffers, replacing every register and drive.
    fn reset_trial(&mut self, state: &BTreeMap<String, IrValue>) -> Result<(), String> {
        let values = self
            .registers
            .iter()
            .map(|reg| state[&reg.name].clone())
            .collect();
        let state = self
            .compiled
            .initial_state(RegisterInit::Supplied(values))
            .map_err(|e| e.to_string())?;
        self.settled = false;
        self.continuation
            .restore(&state)
            .map_err(|e| e.to_string())?;
        for (drive, field) in self.inputs.iter_mut().zip(self.compiled.inputs()) {
            *drive = zero_ir_value_for_type(&field.ty);
        }
        if let Some(reset) = &self.block.reset {
            self.drive(
                self.block.port_name(reset.port),
                &IrValue::bool(reset.active_low),
            )?;
        }
        Ok(())
    }

    fn name(&self) -> &'static str {
        "Cranelift"
    }

    fn registers(&self) -> Result<BTreeMap<String, IrValue>, String> {
        let state = self.continuation.snapshot().map_err(|e| e.to_string())?;
        Ok(self
            .registers
            .iter()
            .zip(state.values())
            .map(|(r, value)| (r.name.clone(), value.clone()))
            .collect())
    }
}

impl ClockedHarness for NativeSimulation<'_> {
    fn drive(&mut self, name: &str, value: &IrValue) -> Result<(), String> {
        let &i = self
            .ports
            .get(name)
            .ok_or_else(|| format!("unknown test input '{name}'"))?;
        if value.type_() != self.compiled.inputs()[i].ty {
            return Err(format!("invalid value for test input '{name}'"));
        }
        if self.inputs[i] != *value {
            self.inputs[i] = value.clone();
            self.settled = false;
        }
        Ok(())
    }

    fn tick(&mut self) -> Result<(), ExecutionError> {
        // A changed drive or restored trial invalidates the pending writes.
        // Consume a fresh settle exactly once, even if the edge fails.
        let settled = std::mem::take(&mut self.settled);
        let in_reset = self.block.reset.as_ref().is_some_and(|r| {
            self.inputs[self.ports[self.block.port_name(r.port)]]
                .bits_equals_u64_value(u64::from(!r.active_low))
        });
        // commit() checks assertions. On reset BX masks them throughout the
        // hierarchy, even for linked callees without a reset guard.
        let edge = if settled && !in_reset {
            self.continuation.commit()
        } else {
            #[cfg(test)]
            {
                self.evaluation_requests += 1;
            }
            if in_reset {
                self.continuation.tick_without_assertions(&self.inputs)
            } else {
                self.continuation.tick(&self.inputs)
            }
        };
        match edge {
            Ok(_) => Ok(()),
            Err(CompiledBlockError::Evaluation(BlockEvalError::Runtime(failure)))
                if !failure.assertion_failures.is_empty() =>
            {
                let assertion = &failure.assertion_failures[0];
                Err(ExecutionError::Assertion(ir_assertion_diagnostic(
                    &assertion.label,
                    &assertion.message,
                )))
            }
            Err(e) => Err(e.to_string().into()),
        }
    }

    fn sample(&mut self, index: usize) -> Result<Observed, ExecutionError> {
        // Drives and reset arguments are also harness outputs. Reading a
        // literal neither requires a settle nor makes pending writes fresh.
        if let Some(&Some(value)) = self.literal_outputs.get(index) {
            return Ok(Observed::Known(value.clone()));
        }
        if !self.settled {
            #[cfg(test)]
            {
                self.evaluation_requests += 1;
            }
            self.continuation
                .settle(&self.inputs)
                .map_err(|e| e.to_string())?;
            self.settled = true;
        }
        self.continuation
            .output(index)
            .map(Observed::Known)
            .map_err(|e| e.to_string().into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_runner::{Execution, Harness, compile_tests};
    use crate::{ImportOptions, ResetBehavior, empty_package};
    use std::path::Path;
    use xlsynth_pir::block_inline::{extract_modeled_block_hierarchy, hierarchy_registers};

    #[test]
    fn literal_drives_and_sampled_edges_need_no_extra_evaluations() -> Result<(), String> {
        // Same drive and sample sequence as default_bypass_returns_credit.
        // Observe both the live input and the value captured on the last edge.
        let source = r#"
block delay(clk, d: bool) -> bool {
    reg q: bool = true;
    q := d;
    q
}
#[test] block sampled_edges() {
    reg d: bool;
    let q = delay(d);
    d := false;
    tick!(rst: true);
    assert_eq(q, true);
    tick!();
    assert_eq((q, d), (false, false));
    d := true;
    assert_eq((q, d), (false, true));
    tick!();
    d := false;
    assert_eq((q, d), (true, false));
}"#;
        let path = Path::new("sampled_edges.bx");
        let tests = compile_tests(
            source,
            path,
            empty_package("sampled_edges"),
            ResetBehavior::default(),
            &ImportOptions::default(),
            true,
        )?;
        let program = &tests.suite.programs[0];
        let top = &program.harness;
        let package = extract_modeled_block_hierarchy(&tests.package.package, top)?;
        let registers = hierarchy_registers(&package)?;
        let compiled = CompiledBlock::compile(&package, top).map_err(|e| e.to_string())?;
        let mut sim =
            NativeSimulation::new(&compiled, package.get_top_block().unwrap(), &registers)?;
        Execution {
            harness: Harness(&mut sim),
            tick: 0,
            active_low: false,
            trace: None,
        }
        .execute(program.steps())
        .map_err(|failure| failure.diagnostic(path, program))?;
        // One reset and four distinct observations. Both ordinary edges
        // consume the preceding settle.
        assert_eq!(sim.evaluation_requests, 5);
        Ok(())
    }
}
