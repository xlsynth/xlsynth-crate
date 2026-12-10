// SPDX-License-Identifier: Apache-2.0

//! Compile a synchronous PIR block once and clock independent simulations.
//!
//! [`CompiledBlock::step`] samples the ordered data inputs and old registers.
//! It returns pre-edge outputs and a new register state. Initialization is
//! explicit, and reset pins are ordinary required inputs. A failed step leaves
//! the original state usable. Traces and covers are collected by default.
//!
//! [`PreparedBlockInstance`] reuses native storage across edges. Both paths
//! support assertion, trace, cover and bounds-assumption events. Per-node
//! observers are available through the PIR interpreter.

mod prepared;
mod queue;
mod schedule;
pub use prepared::{BlockInputBinding, BlockOutputPort, PreparedBlockInstance};

use thiserror::Error;
use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{
    BlockCycleEvents, BlockCycleResult, BlockEvalError, BlockEvalField, BlockState, PreparedBlock,
    RegisterInit,
};
use xlsynth_pir::ir::Package;
use xlsynth_pir::ir_eval;
use xlsynth_pir::ir_inline::package_with_reachable_callees;
use xlsynth_pir::ir_verify::verify_package;

use crate::{
    AssumptionFailureKind, CompilerError, ExecutionContext, ExecutionOptions, ExecutionResult,
    NodeSchedule, PirFunctionCompiler,
};

/// An error preparing or evaluating a block, or compiling or calling native
/// code.
#[derive(Debug, Error)]
pub enum CompiledBlockError {
    #[error(transparent)]
    Evaluation(#[from] BlockEvalError),
    #[error(transparent)]
    Compiler(#[from] CompilerError),
}

/// A validated cycle plan and its reachable functions, ready for JIT
/// compilation.
pub struct BlockCompilation {
    plan: PreparedBlock,
    package: Package,
    top: String,
}

impl BlockCompilation {
    /// Projects the named block and packages the functions called during a
    /// clock.
    pub fn prepare(package: &Package, top: &str) -> Result<Self, CompiledBlockError> {
        let plan = PreparedBlock::prepare(package, top)?;
        // Keep original call sites and register dependencies available during
        // code generation. PreparedBlock has already verified the package.
        Ok(Self {
            plan,
            package: package.clone(),
            top: top.to_owned(),
        })
    }

    /// Generates executable code for the previously prepared block and its
    /// callees.
    pub fn compile(self) -> Result<CompiledBlock, CompiledBlockError> {
        let code = if let Some(code) =
            schedule::Schedule::compile(&self.package, &self.top, &self.plan)?
        {
            Code::Scheduled(code)
        } else {
            let package = package_with_reachable_callees(&self.package, self.plan.function())
                .map_err(CompilerError::InvalidFunction)?;
            verify_package(&package).map_err(|e| CompilerError::InvalidFunction(e.to_string()))?;
            Code::Native(PirFunctionCompiler::compile_functions(
                Some(&package),
                self.plan.function(),
                NodeSchedule::Interpreter,
            )?)
        };
        Ok(CompiledBlock {
            plan: self.plan,
            code,
        })
    }
}

/// Native code and interface shared by independent simulations of one block.
pub struct CompiledBlock {
    plan: PreparedBlock,
    code: Code,
}

/// Pure, batchable graphs can run as a schedule of native kernels.
enum Code {
    Scheduled(schedule::Schedule),
    Native(PirFunctionCompiler),
}

impl CompiledBlock {
    /// Prepares and compiles the selected block, including its modeled
    /// instances.
    pub fn compile(package: &Package, top: &str) -> Result<Self, CompiledBlockError> {
        BlockCompilation::prepare(package, top)?.compile()
    }

    /// Reports whether preparation selected a schedule of native kernels.
    pub fn is_scheduled(&self) -> bool {
        matches!(self.code, Code::Scheduled(_))
    }

    /// Data inputs in port order, including wired reset pins. The clock is
    /// implicit.
    pub fn inputs(&self) -> &[BlockEvalField] {
        self.plan.inputs()
    }

    /// Sampled outputs in port order.
    pub fn outputs(&self) -> &[BlockEvalField] {
        self.plan.outputs()
    }

    /// Registers in declaration order, followed by child instances in preorder.
    pub fn registers(&self) -> &[BlockEvalField] {
        self.plan.registers()
    }

    /// Sets the register values before the first clock, independently of reset.
    pub fn initial_state(&self, init: RegisterInit) -> Result<BlockState, CompiledBlockError> {
        Ok(self.plan.initial_state(init)?)
    }

    /// Executes one edge, collecting all traces and covers.
    pub fn step(
        &self,
        state: &BlockState,
        inputs: &[IrValue],
    ) -> Result<BlockCycleResult, CompiledBlockError> {
        self.step_with_options(state, inputs, ExecutionOptions::collect_all())
    }

    /// Executes one edge with configurable observations. Assertion and bounds
    /// failures are always checked before register writes are resolved.
    pub fn step_with_options(
        &self,
        state: &BlockState,
        inputs: &[IrValue],
        options: ExecutionOptions,
    ) -> Result<BlockCycleResult, CompiledBlockError> {
        self.plan.validate_state(state)?;
        self.plan.validate_inputs(inputs)?;
        let Code::Native(compiler) = &self.code else {
            let mut instance =
                self.prepare_instance_with_options(RegisterInit::AllZeros, options)?;
            instance.restore(state)?;
            let events = instance.tick(inputs)?;
            return Ok(BlockCycleResult {
                outputs: (0..self.outputs().len())
                    .map(|i| instance.output(i))
                    .collect::<Result<_, _>>()?,
                next_state: instance.snapshot()?,
                trace_messages: events.trace_messages,
                cover_counts: events.cover_counts,
            });
        };
        let args = inputs.iter().chain(state.values());
        let mut context = ExecutionContext::new_in_execution_order(compiler.metadata(), options);
        let result = compiler.run_ir_values_with_context(args, &mut context)?;
        let events = self.decode_events(result.events)?;
        Ok(self.plan.finish_cycle(state, result.value, events)?)
    }

    /// Translates native diagnostics into the shared PIR block result.
    fn decode_events(
        &self,
        events: ExecutionResult,
    ) -> Result<BlockCycleEvents, CompiledBlockError> {
        let assertions = events
            .assertion_failures
            .into_iter()
            .map(|a| ir_eval::AssertionFailure {
                message: a.message,
                label: a.label,
            })
            .collect();
        let assumptions = events
            .assumption_failures
            .into_iter()
            .map(|a| ir_eval::AssumptionFailure {
                node_text_id: a.node_text_id,
                kind: match a.kind {
                    AssumptionFailureKind::ArrayIndexOutOfBounds => {
                        ir_eval::AssumptionFailureKind::ArrayIndexOutOfBounds
                    }
                    AssumptionFailureKind::ArrayUpdateOutOfBounds => {
                        ir_eval::AssumptionFailureKind::ArrayUpdateOutOfBounds
                    }
                },
            })
            .collect();
        let traces = events
            .trace_messages
            .into_iter()
            .map(|t| ir_eval::TraceMessage {
                message: t.message,
                verbosity: t.verbosity,
            })
            .collect();
        let covers = events
            .cover_counts
            .into_iter()
            .map(|c| ir_eval::CoverCount {
                node_text_id: c.node_text_id,
                label: c.label,
                count: c.count,
            })
            .collect();
        Ok(self
            .plan
            .check_events(assertions, assumptions, traces, covers)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_pir::block_eval::BlockEvaluator;
    use xlsynth_pir::ir_parser::Parser;

    const SWAP: &str = r#"package test

fn swap(q: bits[64] id=1, x: bits[64] id=2) -> bits[64] {
  lo: bits[32] = bit_slice(x, start=0, width=32, id=3)
  hi: bits[32] = bit_slice(x, start=32, width=32, id=4)
  ret v: bits[64] = concat(lo, hi, id=5)
}

top block pair(clk: clock, en: bits[1], x: bits[64], y: bits[128]) {
  reg a(bits[64])
  reg b(bits[64])
  en: bits[1] = input_port(name=en, id=6)
  x: bits[64] = input_port(name=x, id=7)
  ra: bits[64] = register_read(register=a, id=8)
  rb: bits[64] = register_read(register=b, id=9)
  z: bits[64] = literal(value=0, id=10)
  first: bits[64] = invoke(z, x, to_apply=swap, id=11)
  second: bits[64] = invoke(z, ra, to_apply=swap, id=12)
  gate: bits[64] = sel(en, cases=[z, first], id=13)
  wa: () = register_write(gate, register=a, id=14)
  wb: () = register_write(second, register=b, id=15)
  both: bits[128] = concat(rb, ra, id=16)
  y: () = output_port(both, name=y, id=17)
}"#;

    fn compiled(source: &str) -> CompiledBlock {
        let package = Parser::new(source).parse_and_verify_package().unwrap();
        CompiledBlock::compile(&package, "pair").unwrap()
    }

    #[test]
    fn scheduled_tick_preserves_sampling_restore_and_isolation() {
        let block = compiled(SWAP);
        assert!(block.is_scheduled());
        let reversed = block.bind_inputs(&["x", "en"]).unwrap();
        let y = block.bind_output("y").unwrap();
        let mut a = block.prepare_instance(RegisterInit::AllZeros).unwrap();
        let mut b = block.prepare_instance(RegisterInit::AllZeros).unwrap();
        let x = IrValue::u64(7);
        let hot = [IrValue::bool(true), x.clone()];
        let idle = [IrValue::bool(false), x.clone()];
        let initial = a.snapshot().unwrap();
        let step = block.step(&initial, &hot).unwrap();
        a.tick_bound(&reversed, &[x.clone(), IrValue::bool(true)])
            .unwrap();
        assert_eq!(a.snapshot().unwrap().values(), step.next_state.values());
        assert_eq!(a.read_output(&y).unwrap(), step.outputs[0]);
        let save = a.snapshot().unwrap();
        assert!(
            a.tick(&[IrValue::bool(false), IrValue::bool(true)])
                .is_err()
        );
        assert_eq!(a.snapshot().unwrap().values(), save.values());
        assert_eq!(a.output(0).unwrap(), step.outputs[0]);
        b.tick(&idle).unwrap();
        a.tick(&idle).unwrap();
        let before = a.output(0).unwrap();
        assert_eq!(before.as_bits().unwrap().limbs(), &[7 << 32, 0]);
        assert_eq!(
            a.snapshot().unwrap().values(),
            &[IrValue::u64(0), x.clone()]
        );
        assert_eq!(b.snapshot().unwrap().values(), initial.values());
        a.restore(&save).unwrap();
        assert!(a.output(0).is_err());
        a.tick(&idle).unwrap();
        b.restore(&save).unwrap();
        b.tick(&idle).unwrap();
        assert_eq!(a.output(0).unwrap(), before);
        assert_eq!(
            b.snapshot().unwrap().values(),
            a.snapshot().unwrap().values()
        );
    }

    #[test]
    fn dependent_pair_uses_ordinary_backend() {
        let block = compiled(&SWAP.replace("invoke(z, ra", "invoke(z, first"));
        assert!(!block.is_scheduled());
        let mut instance = block.prepare_instance(RegisterInit::AllZeros).unwrap();
        instance
            .tick(&[IrValue::bool(true), IrValue::u64(7)])
            .unwrap();
        assert_eq!(
            instance.snapshot().unwrap().values(),
            &[IrValue::u64(7 << 32), IrValue::u64(7)]
        );
    }

    /// Canonicalization may expose independent calls through projections,
    /// but must preserve the order of concatenated fields and the edge.
    #[test]
    fn projects_constructor_wiring_and_constant_dynamic_slices() {
        let source = SWAP
            .replace(
                "lo: bits[32] = bit_slice(x, start=0, width=32, id=3)",
                r#"offset: bits[128] = literal(value=0, id=18)
  low: bits[16] = dynamic_bit_slice(x, offset, width=16, id=19)
  mid: bits[16] = bit_slice(x, start=16, width=16, id=20)
  lo: bits[32] = concat(mid, low, id=3)"#,
            )
            .replace(
                "gate: bits[64] = sel(en, cases=[z, first]",
                r#"fields: (bits[64], bits[64]) = tuple(first, second, id=21)
  chosen: bits[64] = tuple_index(fields, index=0, id=22)
  wire: bits[64] = identity(chosen, id=23)
  gate: bits[64] = sel(en, cases=[z, wire]"#,
            );
        let block = compiled(&source);
        assert!(block.is_scheduled());
        let mut instance = block.prepare_instance(RegisterInit::AllZeros).unwrap();
        let x = 0x98ab_2345_6789_cdefu64;
        instance
            .tick(&[IrValue::bool(true), IrValue::u64(x)])
            .unwrap();
        assert_eq!(
            instance.snapshot().unwrap().values()[0],
            IrValue::u64(x.rotate_left(32))
        );
        instance
            .tick(&[IrValue::bool(false), IrValue::u64(x)])
            .unwrap();
        assert_eq!(
            instance.snapshot().unwrap().values(),
            &[IrValue::u64(0), IrValue::u64(x)]
        );
    }

    #[test]
    fn unused_checked_access_keeps_its_failure_and_rolls_back() {
        for access in [
            "bad: bits[64] = array_index(arr, indices=[x], assumed_in_bounds=true, id=19)",
            "bad: bits[64][2] = array_update(arr, x, indices=[x], assumed_in_bounds=true, id=19)",
        ] {
            let source = SWAP.replace(
                "ret v:",
                &format!("arr: bits[64][2] = array(q, x, id=18)\n  {access}\n  ret v:"),
            );
            let block = compiled(&source);
            assert!(!block.is_scheduled());
            let mut instance = block.prepare_instance(RegisterInit::AllZeros).unwrap();
            let before = instance.snapshot().unwrap();
            // A false guard cannot suppress effects of the first call.
            assert!(
                instance
                    .tick(&[IrValue::bool(false), IrValue::u64(2)])
                    .is_err()
            );
            assert_eq!(instance.snapshot().unwrap().values(), before.values());
            instance
                .tick(&[IrValue::bool(true), IrValue::u64(1)])
                .unwrap();
            assert_eq!(
                instance.snapshot().unwrap().values()[0],
                IrValue::u64(1 << 32)
            );
        }
    }

    /// An index wider than the array address clamps to the final element.
    /// A dynamic slice crossing the end must continue to zero-fill.
    #[test]
    fn projected_lookup_preserves_out_of_range_inputs() {
        let source = SWAP
            .replace(
                "top block",
                r#"fn lookup(q: bits[64] id=18, x: bits[64] id=19) -> bits[64] {
  i: bits[2] = bit_slice(x, start=0, width=2, id=20)
  one: bits[64] = literal(value=1, id=21)
  base: bits[64] = literal(value=63, id=22)
  shifted: bits[64] = dynamic_bit_slice(x, base, width=64, id=23)
  table: bits[64][3] = array(q, one, shifted, id=24)
  ret v: bits[64] = array_index(table, indices=[i], id=25)
}

top block"#,
            )
            .replace(
                "first: bits[64] = invoke(z, x,",
                r#"result: bits[64] = invoke(z, x, to_apply=lookup, id=26)
  first: bits[64] = invoke(z, result,"#,
            );
        let pkg = Parser::new(&source).parse_and_verify_package().unwrap();
        let oracle = BlockEvaluator::prepare(&pkg, "pair").unwrap();
        let block = CompiledBlock::compile(&pkg, "pair").unwrap();
        assert!(block.is_scheduled());
        let mut instance = block.prepare_instance(RegisterInit::AllZeros).unwrap();
        let mut state = oracle.initial_state(RegisterInit::AllZeros).unwrap();
        for x in [0, 1, 2, 3, 1 << 63, (1 << 63) + 2, u64::MAX] {
            let inputs = [IrValue::bool(true), IrValue::u64(x)];
            let expected = oracle.step(&state, &inputs).unwrap();
            state = expected.next_state;
            instance.tick(&inputs).unwrap();
            assert_eq!(instance.output(0).unwrap(), expected.outputs[0]);
            assert_eq!(instance.snapshot().unwrap().values(), state.values());
        }
    }

    /// A collision reads the old element; clearing RAM takes priority over a
    /// write.
    #[test]
    fn scheduled_ram_matches_interpreter_through_restore_and_reset() {
        let source = SWAP
            .replace(
                "  reg a(bits[64])",
                "  reg mem(bits[65][2])\n  reg a(bits[64])",
            )
            .replace(
                "  first: bits[64] = invoke(z, x,",
                r#"  ram: bits[65][2] = register_read(register=mem, id=18)
  addr: bits[1] = bit_slice(x, start=0, width=1, id=19)
  rst: bits[1] = bit_slice(x, start=4, width=1, id=20)
  word: bits[65] = concat(en, x, id=21)
  written: bits[65][2] = array_update(ram, word, indices=[addr], id=22)
  updated: bits[65][2] = sel(en, cases=[ram, written], id=23)
  empty: bits[65][2] = literal(value=[0, 0], id=24)
  next_mem: bits[65][2] = sel(rst, cases=[updated, empty], id=25)
  save: () = register_write(next_mem, register=mem, id=26)
  old_word: bits[65] = array_index(ram, indices=[addr], id=27)
  upper: bits[64] = bit_slice(old_word, start=1, width=64, id=28)
  first: bits[64] = invoke(z, upper,"#,
            );
        let package = Parser::new(&source).parse_and_verify_package().unwrap();
        let oracle = BlockEvaluator::prepare(&package, "pair").unwrap();
        let block = CompiledBlock::compile(&package, "pair").unwrap();
        assert!(block.is_scheduled());
        let mut state = oracle.initial_state(RegisterInit::AllZeros).unwrap();
        let mut instance = block.prepare_instance(RegisterInit::AllZeros).unwrap();
        let mut saved = None;
        for i in 0..70 {
            let inputs = [IrValue::bool(i % 5 != 0), IrValue::u64(i)];
            let expected = oracle.step(&state, &inputs).unwrap();
            state = expected.next_state;
            instance.tick(&inputs).unwrap();
            assert_eq!(instance.output(0).unwrap(), expected.outputs[0]);
            assert_eq!(instance.snapshot().unwrap().values(), state.values());
            if i == 14 {
                saved = Some((state.clone(), instance.snapshot().unwrap()));
            }
            if i == 31 {
                let (baseline, snapshot) = saved.take().unwrap();
                state = baseline;
                instance.restore(&snapshot).unwrap();
            }
        }
    }
}
