// SPDX-License-Identifier: Apache-2.0

//! Bind BX test state and assertions to the signals of each RTL instance.

use std::collections::BTreeMap;

use xlsynth_codegen::{
    BlockCodegenOptions, ModuleSimulationSignals, emit_system_verilog_for_simulation,
    prepare_block_for_simulation,
};
use xlsynth_pir::IrValue;
use xlsynth_pir::block_inline::{
    extract_modeled_block_hierarchy, hierarchy_registers, qualified_assertion_label, qualified_path,
};
use xlsynth_pir::ir::{self, NodePayload, Package, PackageMember, Type};
use xlsynth_pir::ir_value_utils::{
    flatten_ir_value_to_lsb0_bits_for_type, ir_value_from_lsb0_bits_with_layout,
};
use xlsynth_vastly::{
    DriveContext, FixtureRunner, InputPortHandle, LogicBit, Signedness, Value4,
    compile_pipeline_module_with_top_without_spans,
};

use super::trial_hierarchy::check_layout;
use super::{ExecutionError, ir_assertion_diagnostic};
use crate::lower::block_assertions::bypass_assertion_traces;

/// One typed stimulus input and its current drive. Zero-width inputs have no
/// corresponding RTL port.
struct Input {
    ty: Type,
    drive: Option<(InputPortHandle, Value4)>,
}

/// Connects a logical PIR register to its packed RTL signal. A zero-width
/// register participates in the IR state without requiring an RTL signal.
struct Register {
    ty: Type,
    rtl_name: Option<String>,
}

/// One instance's predicate sampled just before the active edge.
struct AssertionProbe {
    signal: String,
    diagnostic: String,
}

/// A settled output or the four-state diagnostic for an unknown observation.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Observed {
    Known(IrValue),
    Unknown(String),
}

/// Simulates the test's connected hardware, preserving both input drives and
/// register state between statements.
pub(super) struct Simulation {
    runner: FixtureRunner,
    inputs: BTreeMap<String, Input>,
    registers: BTreeMap<String, Register>,
    outputs: Vec<(String, Type)>,
    assertion_probes: Vec<AssertionProbe>,
    /// Physical reset port and its inactive level, if the block declares one.
    reset: Option<(String, bool)>,
    settled: Option<BTreeMap<String, Value4>>,
}

impl Simulation {
    pub(super) fn new(
        package: &Package,
        top: &str,
        max_added_nodes: usize,
    ) -> Result<Self, String> {
        let hierarchy = extract_modeled_block_hierarchy(package, top)?;
        let package =
            prepare_block_for_simulation(hierarchy, max_added_nodes).map_err(|e| e.to_string())?;
        // Check the expansion budget before allocating state for every
        // instance.
        let registers = hierarchy_registers(&package)?;
        Self::from_prepared(package, &registers)
    }

    /// Use the same physical register bindings for concrete and X trials.
    pub(super) fn for_trials(
        hierarchy: Package,
        max_added_nodes: usize,
        registers: &[ir::Register],
    ) -> Result<Self, String> {
        let package =
            prepare_block_for_simulation(hierarchy, max_added_nodes).map_err(|e| e.to_string())?;
        Self::from_prepared(package, registers)
    }

    /// Compile the named top and bind its elaborated state to the trial layout.
    fn from_prepared(mut package: Package, registers: &[ir::Register]) -> Result<Self, String> {
        prepare_simulation_nodes(&mut package)?;
        let block = package.get_top_block().ok_or("missing test block")?;
        let outputs = block
            .output_ports()
            .map(|port| {
                (
                    block.port_name(port).to_owned(),
                    block.port_type(port).clone(),
                )
            })
            .collect();
        let reset = block.reset.as_ref();
        let rtl = emit_system_verilog_for_simulation(
            &package,
            &BlockCodegenOptions {
                emit_sv_types: false,
                emit_asserts: false, // The fixture checks predicates at the active edge.
                ..Default::default()
            },
        )
        .map_err(|e| e.to_string())?;
        let module =
            compile_pipeline_module_with_top_without_spans(&rtl.system_verilog, &block.name)
                .map_err(|e| format!("could not compile test RTL: {e:?}"))?;
        let runner = FixtureRunner::from_compiled(module).map_err(|e| format!("{e:?}"))?;
        let mut inputs = BTreeMap::new();
        for port in block.input_ports() {
            let name = block.port_name(port);
            let ty = block.port_type(port);
            let width = u32::try_from(ty.bit_count()).map_err(|_| "RTL input is too wide")?;
            let inactive_reset = reset.filter(|r| r.port == port).map(|r| r.active_low);
            let drive = if width == 0 {
                None
            } else {
                let handle = runner
                    .port_bindings()
                    .input_with_width(name, width)
                    .map_err(|e| format!("{e:?}"))?;
                let value = if let Some(level) = inactive_reset {
                    Value4::from_u64(1, Signedness::Unsigned, u64::from(level))
                } else {
                    Value4::new(
                        width,
                        Signedness::Unsigned,
                        vec![LogicBit::X; width as usize],
                    )
                };
                Some((handle, value))
            };
            inputs.insert(
                name.to_owned(),
                Input {
                    ty: ty.clone(),
                    drive,
                },
            );
        }
        let bindings = SimulationBindings::resolve(&package, &rtl.modules, registers)?;
        Ok(Self {
            runner,
            inputs,
            registers: bindings.registers,
            outputs,
            assertion_probes: bindings.assertion_probes,
            reset: reset.map(|r| (block.port_name(r.port).to_owned(), r.active_low)),
            settled: None,
        })
    }

    /// Clears test drives, sampled outputs and clock history, then installs the
    /// trial's concrete power-up values, or all-X when running an X-state
    /// check.
    pub(super) fn reset_trial(
        &mut self,
        initial: Option<&BTreeMap<String, IrValue>>,
    ) -> Result<(), String> {
        if let Some(initial) = initial {
            if self.registers.keys().ne(initial.keys()) {
                return Err("initial state must supply exactly the test registers".into());
            }
            let mut state = BTreeMap::new();
            for (name, register) in &self.registers {
                let value = &initial[name];
                if value.type_() != register.ty {
                    return Err(format!(
                        "initial register '{name}' expects {}, got {}",
                        register.ty,
                        value.type_()
                    ));
                }
                if let Some(rtl_name) = &register.rtl_name {
                    state.insert(
                        rtl_name.clone(),
                        packed_value(value, &register.ty, Signedness::Unsigned)?,
                    );
                }
            }
            self.runner
                .reset_with_state(state)
                .map_err(|e| format!("{e:?}"))?;
        } else {
            self.runner.reset_state_x();
        }
        // Both QuickCheck executions begin with identical testbench drives.
        // Only the DUT register state differs between concrete and X trials.
        for (name, input) in &mut self.inputs {
            if let Some((handle, drive)) = &mut input.drive {
                let level = self
                    .reset
                    .as_ref()
                    .is_some_and(|(port, inactive)| name == port && *inactive);
                *drive = Value4::from_u64(handle.width(), handle.signedness(), u64::from(level));
            }
        }
        self.settled = None;
        Ok(())
    }

    /// Updates one drive immediately; register values change at the next edge.
    pub(super) fn drive(&mut self, port: &str, value: &IrValue) -> Result<(), String> {
        let input = self
            .inputs
            .get_mut(port)
            .ok_or_else(|| format!("unknown test input '{port}'"))?;
        let ty = value.type_();
        if input.ty != ty {
            return Err(format!(
                "test input '{port}' expects {}, got {ty}",
                input.ty
            ));
        }
        if let Some((handle, drive)) = &mut input.drive {
            *drive = packed_value(value, &input.ty, handle.signedness())?;
            self.settled = None;
        }
        Ok(())
    }

    /// Advances every connected instance on the same rising edge.
    pub(super) fn tick(&mut self) -> Result<(), ExecutionError> {
        let edge = self
            .runner
            .step_cycle_with_drive(&mut [], |ctx| apply_drives(&self.inputs, ctx))
            .map_err(|e| format!("test clock edge failed: {e:?}"))?;
        self.settled = Some(edge.outputs);
        if self.reset.as_ref().is_none_or(|(port, inactive)| {
            edge.inputs[port].to_u64_if_known() == Some(u64::from(*inactive))
        }) {
            for probe in &self.assertion_probes {
                let value = edge
                    .pre_outputs
                    .get(&probe.signal)
                    .ok_or_else(|| format!("test RTL has no assertion probe '{}'", probe.signal))?;
                if value.bit(0) == LogicBit::Zero {
                    return Err(ExecutionError::Assertion(probe.diagnostic.clone()));
                }
            }
        }
        Ok(())
    }

    /// Returns the typed output after the most recent stimulus or clock edge.
    #[cfg(test)]
    fn output(&mut self, index: usize) -> Result<IrValue, String> {
        match self.output_observed(index)? {
            Observed::Known(value) => Ok(value),
            Observed::Unknown(diagnostic) => Err(diagnostic),
        }
    }

    /// Keeps X/Z observations distinct from failures to simulate or sample.
    pub(super) fn output_observed(&mut self, index: usize) -> Result<Observed, String> {
        let (name, ty) = self
            .outputs
            .get(index)
            .ok_or_else(|| format!("no test output at index {index}"))?;
        if ty.bit_count() == 0 {
            return ir_value_from_lsb0_bits_with_layout(ty, &[]).map(Observed::Known);
        }
        if self.settled.is_none() {
            self.settled = Some(
                self.runner
                    .sample_with_drive(|ctx| apply_drives(&self.inputs, ctx))
                    .map_err(|e| format!("could not sample test output: {e:?}"))?,
            );
        }
        let value = self
            .settled
            .as_ref()
            .and_then(|values| values.get(name))
            .ok_or_else(|| format!("test RTL has no output '{name}'"))?;
        unpack_sample("output", name, ty, value)
    }
}

/// Decode a typed RTL observation without converting X or Z to a concrete bit.
fn unpack_sample(kind: &str, name: &str, ty: &Type, value: &Value4) -> Result<Observed, String> {
    if value.has_unknown() {
        return Ok(Observed::Unknown(format!(
            "{kind} '{name}' contains unknown bits: {}'b{}",
            value.width,
            value.to_bit_string_msb_first()
        )));
    }
    let bits: Vec<bool> = value
        .bits_lsb_first()
        .iter()
        .map(|&b| b == LogicBit::One)
        .collect();
    ir_value_from_lsb0_bits_with_layout(ty, &bits).map(Observed::Known)
}

impl super::backends::ConcreteCircuit for Simulation {
    fn name(&self) -> &'static str {
        "Vastly"
    }

    fn rtl(&mut self) -> Option<&mut Simulation> {
        Some(self)
    }

    fn reset_trial(&mut self, state: &BTreeMap<String, IrValue>) -> Result<(), String> {
        self.reset_trial(Some(state))
    }

    fn registers(&self) -> Result<BTreeMap<String, IrValue>, String> {
        self.registers
            .iter()
            .map(|(name, reg)| {
                let value = match &reg.rtl_name {
                    Some(signal) => {
                        let value = self
                            .runner
                            .register_value(signal)
                            .ok_or_else(|| format!("missing RTL register '{signal}'"))?;
                        match unpack_sample("Vastly register", name, &reg.ty, value)? {
                            Observed::Known(value) => value,
                            Observed::Unknown(message) => return Err(message),
                        }
                    }
                    // Zero-width registers do not require an RTL signal.
                    None => ir_value_from_lsb0_bits_with_layout(&reg.ty, &[])?,
                };
                Ok((name.clone(), value))
            })
            .collect()
    }
}

/// Apply the test runner's reset, size and array semantics to every emitted
/// definition, including linked models and expanded helper bodies.
fn prepare_simulation_nodes(package: &mut Package) -> Result<(), String> {
    for member in &mut package.members {
        let PackageMember::Block(block) = member else {
            continue;
        };
        if block.reset.as_ref().is_some_and(|r| r.asynchronous)
            && block.nodes.iter().any(|node| {
                matches!(node.payload, NodePayload::RegisterWrite { arg, reset: Some(_), .. }
                    if block.get_node_ty(arg).bit_count() != 0)
            })
        {
            return Err("BX test simulation does not support asynchronous reset".to_owned());
        }
        // FixtureRunner observes assertion predicates and does not consume
        // displays. A clockless linked child would emit an unsupported always
        // @(*).
        if block.clock_port_name().is_none() {
            bypass_assertion_traces(block);
        }
        for node in &mut block.nodes {
            crate::typed::check_value_materialization(&node.ty)?;
            // Simulation must clamp even when production RTL omits the check.
            if let NodePayload::ArrayIndex {
                assumed_in_bounds, ..
            }
            | NodePayload::ArrayUpdate {
                assumed_in_bounds, ..
            } = &mut node.payload
            {
                *assumed_in_bounds = false;
            }
        }
    }
    Ok(())
}

/// Maps the stable replay namespace and diagnostics to elaborated RTL names.
struct SimulationBindings {
    registers: BTreeMap<String, Register>,
    assertion_probes: Vec<AssertionProbe>,
}

impl SimulationBindings {
    /// Visit local declarations before children, matching PIR register order.
    /// RTL renaming and logical witness name disambiguation are independent.
    fn resolve(
        package: &Package,
        modules: &BTreeMap<String, ModuleSimulationSignals>,
        logical: &[ir::Register],
    ) -> Result<Self, String> {
        let blocks: BTreeMap<_, _> = package
            .members
            .iter()
            .filter_map(|member| match member {
                PackageMember::Block(block) => Some((block.name.as_str(), block)),
                PackageMember::Function(_) => None,
            })
            .collect();
        let top = package.get_top_block().ok_or("missing simulation top")?;
        let mut pending = vec![(String::new(), String::new(), top)];
        let mut physical = Vec::with_capacity(logical.len());
        let mut assertion_probes = Vec::new();
        while let Some((path, prefix, block)) = pending.pop() {
            let names = modules
                .get(&block.name)
                .ok_or_else(|| format!("missing simulation signals for block '{}'", block.name))?;
            for reg in &block.registers {
                let rtl_name = names
                    .register_names
                    .get(&reg.name)
                    .map(|name| format!("{prefix}{name}"));
                if reg.ty.bit_count() != 0 && rtl_name.is_none() {
                    return Err(format!(
                        "test RTL has no signal for register '{prefix}{}'",
                        reg.name
                    ));
                }
                physical.push(Register {
                    ty: reg.ty.clone(),
                    rtl_name,
                });
            }
            for probe in &names.assertion_probes {
                let node = block.get_node(probe.node);
                let NodePayload::Assert { label, message, .. } = &node.payload else {
                    return Err(format!("invalid assertion probe '{}'", probe.signal));
                };
                let label = qualified_assertion_label(&path, label, node.text_id);
                assertion_probes.push(AssertionProbe {
                    signal: format!("{prefix}{}", probe.signal),
                    diagnostic: ir_assertion_diagnostic(&label, message),
                });
            }
            for child in block.instantiations.iter().rev() {
                let instance = &names.instance_names[&child.name];
                pending.push((
                    qualified_path(&path, &child.name),
                    format!("{prefix}{instance}."),
                    blocks[child.block.as_str()],
                ));
            }
        }
        check_layout(logical, physical.iter().map(|reg| &reg.ty))?;
        let registers = logical
            .iter()
            .zip(physical)
            .map(|(slot, reg)| (slot.name.clone(), reg))
            .collect();
        Ok(Self {
            registers,
            assertion_probes,
        })
    }
}

/// Packs tuple tails and array heads into the least significant RTL bits.
fn packed_value(value: &IrValue, ty: &Type, signedness: Signedness) -> Result<Value4, String> {
    let width = u32::try_from(ty.bit_count()).map_err(|_| "RTL value is too wide")?;
    let mut bits = Vec::with_capacity(width as usize);
    flatten_ir_value_to_lsb0_bits_for_type(value, ty, &mut bits)?;
    let bits = bits
        .into_iter()
        .map(|bit| if bit { LogicBit::One } else { LogicBit::Zero })
        .collect();
    Ok(Value4::new(width, signedness, bits))
}

/// Applies persistent stimulus to a fresh sampling or ticking context.
fn apply_drives(
    inputs: &BTreeMap<String, Input>,
    ctx: &mut DriveContext<'_>,
) -> xlsynth_vastly::Result<()> {
    for (handle, value) in inputs.values().filter_map(|input| input.drive.as_ref()) {
        ctx.set(handle, value.clone())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use xlsynth_codegen::DEFAULT_MAX_RTL_EXPANSION_NODES;
    use xlsynth_pir::block_eval::test_fixtures;
    use xlsynth_pir::ir_parser::{Parser, parse_xls_ir_package};

    use super::*;
    use crate::{ImportOptions, ResetBehavior, compile, empty_package, run_tests};

    const SOURCE: &str = r#"
#![allow(block_reset_signal)]
type Payload = (uN[80], u4[2], ());
block delay(clk, data: Payload) -> Payload {
    reg q: Payload = zero!<Payload>();
    q := data;
    q
}
pub block sample(clk, rst, data: Payload) -> (Payload, Payload, bool, ()) {
    let q = delay(data);
    (data, q, rst, ())
}
"#;

    #[test]
    fn assertions_sample_private_predicates_before_the_edge() -> Result<(), ExecutionError> {
        let source = r#"pub block sample(clk, __assert_probe_0: bool, good: bool) -> bool {
            reg q: bool;
            q := __assert_probe_0;
            assert!(q, "first");
            assert!(good, "second");
            q
        }"#;
        let package = compile(source, empty_package("sample"), ResetBehavior::default())?;
        let mut sim = Simulation::new(&package, "sample", DEFAULT_MAX_RTL_EXPANSION_NODES)?;
        sim.drive("__assert_probe_0", &IrValue::bool(false))?;
        sim.drive("good", &IrValue::bool(false))?;
        // q is X before this first edge, but the second assertion is false.
        assert_eq!(
            sim.tick(),
            Err(ExecutionError::Assertion(
                "IR assertion 'second' failed: assertion failed at 5:13".into()
            ))
        );
        sim.drive("__assert_probe_0", &IrValue::bool(true))?;
        sim.drive("good", &IrValue::bool(true))?;
        // q will become true at this edge, but the sampled value is false.
        assert_eq!(
            sim.tick(),
            Err(ExecutionError::Assertion(
                "IR assertion 'first' failed: assertion failed at 4:13".into()
            ))
        );
        sim.tick()?;
        Ok(())
    }

    #[test]
    fn drive_settles_aggregates_without_clocking_the_child() -> Result<(), ExecutionError> {
        let zero = IrValue::parse_typed("(bits[80]:0, [bits[4]:0, bits[4]:0], ())")
            .map_err(|e| e.to_string())?;
        let first =
            IrValue::parse_typed("(bits[80]:0xabcdef12345678012345, [bits[4]:2, bits[4]:7], ())")
                .map_err(|e| e.to_string())?;
        let second =
            IrValue::parse_typed("(bits[80]:0xf0000000000000000002, [bits[4]:10, bits[4]:3], ())")
                .map_err(|e| e.to_string())?;
        let asserted = IrValue::make_ubits(1, 1).map_err(|e| e.to_string())?;
        let inactive = IrValue::make_ubits(1, 0).map_err(|e| e.to_string())?;
        for active_low in [false, true] {
            let package = compile(
                SOURCE,
                empty_package("sample"),
                ResetBehavior {
                    asynchronous: false,
                    active_low,
                },
            )?;
            let mut sim = Simulation::new(&package, "sample", DEFAULT_MAX_RTL_EXPANSION_NODES)?;
            sim.drive("data", &first)?;
            assert_eq!(sim.output(0)?, first);
            assert_eq!(
                sim.output(1).unwrap_err(),
                format!(
                    "output 'out_1' contains unknown bits: 88'b{}",
                    "x".repeat(88)
                )
            );
            assert_eq!(sim.output(2)?, inactive);
            assert_eq!(sim.output(3)?, IrValue::make_tuple(&[]));
            sim.tick()?;
            assert_eq!(sim.output(1)?, first);
            sim.drive("data", &second)?;
            assert_eq!(sim.output(0)?, second);
            assert_eq!(sim.output(1)?, first);
            sim.tick()?;
            assert_eq!(sim.output(1)?, second);
            sim.drive("rst", if active_low { &inactive } else { &asserted })?;
            assert_eq!(sim.output(2)?, asserted);
            assert_eq!(sim.output(1)?, second);
            sim.tick()?;
            assert_eq!(sim.output(1)?, zero);
        }
        Ok(())
    }

    #[test]
    fn asynchronous_reset_has_an_explicit_simulation_diagnostic() -> Result<(), String> {
        let package = compile(
            SOURCE,
            empty_package("sample"),
            ResetBehavior {
                asynchronous: true,
                active_low: false,
            },
        )?;
        assert_eq!(
            Simulation::new(&package, "sample", DEFAULT_MAX_RTL_EXPANSION_NODES)
                .err()
                .as_deref(),
            Some("BX test simulation does not support asynchronous reset")
        );
        Ok(())
    }

    #[test]
    fn trials_restart_aggregate_registers_drives_and_observations() -> Result<(), ExecutionError> {
        let package = compile(SOURCE, empty_package("sample"), ResetBehavior::default())?;
        let hierarchy = extract_modeled_block_hierarchy(&package, "sample")?;
        let registers = hierarchy_registers(&hierarchy)?;
        let register = &registers[0];
        let value =
            IrValue::parse_typed("(bits[80]:0xabcdef12345678012345, [bits[4]:2, bits[4]:7], ())")
                .map_err(|e| e.to_string())?;
        let state = BTreeMap::from([(register.name.clone(), value.clone())]);
        let mut sim = Simulation::new(&package, "sample", DEFAULT_MAX_RTL_EXPANSION_NODES)?;
        sim.reset_trial(Some(&state))?;
        assert_eq!(sim.output(1)?, value);
        sim.drive("data", &value)?;
        sim.drive("rst", &IrValue::bool(true))?;
        sim.tick()?;
        assert_ne!(sim.output(1)?, value);
        assert_eq!(sim.runner.cycle(), 1);

        sim.reset_trial(None)?;
        assert_eq!(sim.runner.cycle(), 0);
        assert!(sim.runner.last_inputs().is_empty());
        assert!(sim.runner.last_outputs().is_empty());
        assert_eq!(
            sim.output_observed(1)?,
            Observed::Unknown(format!(
                "output 'out_1' contains unknown bits: 88'b{}",
                "x".repeat(88)
            ))
        );
        let zero = IrValue::parse_typed("(bits[80]:0, [bits[4]:0, bits[4]:0], ())")
            .map_err(|e| e.to_string())?;
        assert_eq!(sim.output(0)?, zero);
        assert_eq!(sim.output(2)?, IrValue::bool(false));
        assert_eq!(sim.output(3)?, IrValue::make_tuple(&[]));

        sim.reset_trial(Some(&state))?;
        assert_eq!(sim.output(1)?, value);
        Ok(())
    }

    #[test]
    fn concrete_state_uses_register_names_after_both_ir_and_rtl_collisions() -> Result<(), String> {
        let package = parse_xls_ir_package(
            r#"package design
block delay(clk: clock, data: bits[8], q: bits[8]) {
  reg r(bits[8])
  data: bits[8] = input_port(name=data, id=1)
  read: bits[8] = register_read(register=r, id=2)
  write: () = register_write(data, register=r, id=3)
  q: () = output_port(read, name=q, id=4)
}
top block sample(clk: clock, data: bits[8], u0__r: bits[8], parent_q: bits[8]) {
  reg u0__r(bits[8])
  reg unit(())
  instantiation u0(block=delay, kind=block)
  data: bits[8] = input_port(name=data, id=11)
  child_drive: () = instantiation_input(data, instantiation=u0, port_name=data, id=12)
  child_q: bits[8] = instantiation_output(instantiation=u0, port_name=q, id=13)
  u0__r: () = output_port(child_q, name=u0__r, id=14)
  parent_read: bits[8] = register_read(register=u0__r, id=15)
  parent_write: () = register_write(data, register=u0__r, id=16)
  parent_q: () = output_port(parent_read, name=parent_q, id=17)
  unit_value: () = register_read(register=unit, id=18)
  unit_write: () = register_write(unit_value, register=unit, id=19)
}"#,
        )
        .map_err(|e| e.to_string())?;
        let child = IrValue::make_ubits(8, 0xa1).map_err(|e| e.to_string())?;
        let parent = IrValue::make_ubits(8, 0x3d).map_err(|e| e.to_string())?;
        let state = BTreeMap::from([
            ("u0__r".into(), parent.clone()),
            ("u0__r__1".into(), child.clone()),
            ("unit".into(), IrValue::make_tuple(&[])),
        ]);
        let mut sim = Simulation::new(&package, "sample", DEFAULT_MAX_RTL_EXPANSION_NODES)?;
        sim.reset_trial(Some(&state))?;
        // The logical name collides with the parent's register. The RTL
        // signal stays inside u0 and is addressed through Vastly's hierarchy.
        assert_eq!(sim.registers["u0__r__1"].rtl_name.as_deref(), Some("u0.r"));
        assert_eq!(
            sim.runner.register_value("u0.r").unwrap().to_u64_if_known(),
            Some(0xa1)
        );
        assert_eq!(sim.output(0)?, child);
        assert_eq!(sim.output(1)?, parent);
        Ok(())
    }

    #[test]
    fn tuple_feedback_preserves_the_original_assertion_path() -> Result<(), ExecutionError> {
        // Driving d from x is acyclic. The two connections differ only in
        // which side of the module boundary extracts the first tuple field.
        let ir = r#"package feedback
block leaf(x: bits[1], d: bits[1], both: (bits[1], bits[1]), first: bits[1]) {
  x: bits[1] = input_port(name=x, id=1)
  d: bits[1] = input_port(name=d, id=2)
  value: (bits[1], bits[1]) = tuple(x, d, id=3)
  item: bits[1] = tuple_index(value, index=0, id=4)
  both: () = output_port(value, name=both, id=5)
  first: () = output_port(item, name=first, id=6)
  start: token = after_all(id=7)
  observed: token = trace(start, x, format="x={}", data_operands=[x], verbosity=0, id=8)
  checked: token = assert(observed, x, message="expected x", label="ok", id=9)
}
top block sample(clk: clock, x: bits[1], y: bits[1]) {
  instantiation output(block=leaf, kind=block)
  x: bits[1] = input_port(name=x, id=10)
  drive: () = instantiation_input(x, instantiation=output, port_name=x, id=11)
  pair: (bits[1], bits[1]) = instantiation_output(instantiation=output, port_name=both, id=12)
  local: bits[1] = instantiation_output(instantiation=output, port_name=first, id=13)
  across: bits[1] = tuple_index(pair, index=0, id=14)
  feedback: () = instantiation_input(local, instantiation=output, port_name=d, id=15)
  y: () = output_port(across, name=y, id=16)
}"#;
        for connection in ["local", "across"] {
            let source = ir.replace("input(local,", &format!("input({connection},"));
            let package = Parser::new(&source)
                .parse_and_verify_package()
                .map_err(|e| e.to_string())?;
            let mut sim = Simulation::new(&package, "sample", DEFAULT_MAX_RTL_EXPANSION_NODES)?;
            if connection == "local" {
                // The aliased child still has a private, hierarchical probe.
                assert!(sim.assertion_probes[0].signal.contains('.'));
            }
            sim.drive("x", &IrValue::bool(true))?;
            sim.tick()?;
            assert_eq!(sim.output(0)?, IrValue::bool(true));
            sim.drive("x", &IrValue::bool(false))?;
            assert_eq!(
                sim.tick(),
                Err(ExecutionError::Assertion(
                    "IR assertion 'output.ok' failed: expected x".to_owned()
                ))
            );
        }
        Ok(())
    }

    #[test]
    fn external_model_remains_a_clocked_instance() -> Result<(), ExecutionError> {
        let package = Parser::new(test_fixtures::MODELED_EXTERNAL)
            .parse_and_verify_package()
            .map_err(|e| e.to_string())?;
        let mut sim = Simulation::new(&package, "top", DEFAULT_MAX_RTL_EXPANSION_NODES)?;
        sim.drive("reset_n", &IrValue::bool(false))?;
        let data = IrValue::make_ubits(8, 17).map_err(|e| e.to_string())?;
        sim.drive("data", &data)?;
        sim.tick()?;
        assert_eq!(
            sim.runner
                .register_value("delay.saved")
                .unwrap()
                .to_u64_if_known(),
            Some(42)
        );
        sim.drive("reset_n", &IrValue::bool(true))?;
        sim.tick()?;
        assert_eq!(sim.output(0)?, data);
        Ok(())
    }

    #[test]
    fn tests_without_dut_or_observed_outputs_can_advance_the_clock() -> Result<(), String> {
        let source = r#"
#[test] block empty() {}
#[test] block clocks_only() { tick!(); tick!(); }
"#;
        let report = run_tests(
            source,
            Path::new("empty.bx"),
            empty_package("empty"),
            ResetBehavior::default(),
            &ImportOptions::default(),
            true,
        )?;
        assert_eq!(report.tests.len(), 2);
        for test in report.tests {
            assert_eq!(test.failure, None, "{}", test.name);
        }
        Ok(())
    }

    #[test]
    fn procedural_checks_follow_operand_order_even_when_inference_opens_a_later_scope()
    -> Result<(), String> {
        let source = r#"fn left(v: bool) -> bool { assert!(v, "first"); v }
fn right(v: bool) -> bool { assert!(v, "second"); v }
#[test] block nested() {
    assert_eq(right(left(false)), { let x = right(false); x });
}
#[test] block looped() {
    assert_eq(for (_, a) in u8:0..1 { left(a) }(false),
              { let x = right(false); x });
}"#;
        let report = run_tests(
            source,
            Path::new("samples.bx"),
            empty_package("samples"),
            ResetBehavior::default(),
            &ImportOptions::default(),
            true,
        )?;
        let failures: Vec<_> = report.tests.iter().map(|t| t.failure.as_deref()).collect();
        assert_eq!(
            failures,
            [
                Some("samples.bx:4:21: test 'nested' at tick 0: assertion failed: call to 'left'"),
                Some("samples.bx:7:5: test 'looped' at tick 0: assertion failed: loop body"),
            ]
        );
        Ok(())
    }

    #[test]
    fn shared_helpers_evaluate_discarded_fields_only_in_pure_tests() -> Result<(), String> {
        let source = r#"extern fn lookup(xs: u8[2], i: u8) -> u8;
fn keep(x: u8) -> u8 {
    let (_, y) = (for (i, a) in u8:1..=u8:2 { lookup([a, x], i) }(x), x);
    y
}
block delay(clk, x: u8) -> u8 {
    reg q: u8;
    q := keep(x);
    q
}
#[test] block clocked() {
    reg x: u8 = u8:10;
    let q = delay(x);
    tick!();
    assert_eq(q, u8:10);
}
#[test] fn pure_helper() { assert_eq(keep(u8:10), u8:10); }
#[test] fn pure_scope() {
    assert_eq({ let (_, y) = (lookup([u8:1, u8:2], u8:2), u8:10); y }, u8:10);
}"#;
        let package = parse_xls_ir_package(
            r#"package mixed
fn lookup(xs: bits[8][2] id=1, i: bits[8] id=2) -> bits[8] {
    expanded: bits[8][1048576] = array_slice(xs, i, width=1048576, id=3)
    ret selected: bits[8] = array_index(expanded, indices=[i], id=4)
}"#,
        )
        .map_err(|e| e.to_string())?;
        let report = run_tests(
            source,
            Path::new("mixed.bx"),
            package,
            ResetBehavior::default(),
            &ImportOptions::default(),
            true,
        )?;
        assert_eq!(report.tests.len(), 3);
        assert_eq!(report.tests[0].failure, None);
        let failure = "value of type bits[8][1048576] exceeds the materialization limit of 1048576";
        assert_eq!(
            report.tests[1].failure,
            Some(format!("mixed.bx:17:28: test 'pure_helper': {failure}"))
        );
        assert_eq!(
            report.tests[2].failure,
            Some(format!("mixed.bx:19:5: test 'pure_scope': {failure}"))
        );
        Ok(())
    }

    #[test]
    fn clocked_dut_samples_a_counted_loop_in_a_helper() -> Result<(), ExecutionError> {
        let source = r#"
fn sum(words: u8[2]) -> u8 {
    for (word, acc) in words { word + acc }(u8:0)
}
block sample(clk, words: u8[2]) -> u8 {
    reg total: u8;
    total := sum(words);
    total
}
"#;
        let package = compile(source, empty_package("design"), ResetBehavior::default())?;
        let mut sim = Simulation::new(&package, "sample", DEFAULT_MAX_RTL_EXPANSION_NODES)?;
        let words = IrValue::parse_typed("[bits[8]:4, bits[8]:7]").map_err(|e| e.to_string())?;
        sim.drive("words", &words)?;
        sim.tick()?;
        assert_eq!(sim.output(0)?, IrValue::make_ubits(8, 11).unwrap());
        Ok(())
    }

    #[test]
    fn clocked_loop_budget_counts_nested_child_instances() -> Result<(), String> {
        let package = parse_xls_ir_package(
            r#"package repeated
fn step(i: bits[16] id=1, carry: bits[1] id=2) -> bits[1] {
    ret carry: bits[1] = param(name=carry, id=2)
}
block leaf() {
    seed: bits[1] = literal(value=0, id=3)
    fold: bits[1] = counted_for(seed, trip_count=2, stride=1, body=step, id=4)
}
block pair() {
    instantiation a(block=leaf, kind=block)
    instantiation b(block=leaf, kind=block)
}
top block harness(clk: clock) {
    instantiation left(block=pair, kind=block)
    instantiation right(block=pair, kind=block)
}
"#,
        )
        .map_err(|e| e.to_string())?;
        // Vastly elaborates four copies of the leaf. Each needs four
        // nodes for its two induction literals and two body invokes.
        assert_eq!(
            Simulation::new(&package, "harness", 15).err().as_deref(),
            Some("expanding calls in block 'leaf' exceeds the budget of 3 additional IR nodes")
        );
        Simulation::new(&package, "harness", 16)?;
        Ok(())
    }

    #[test]
    fn quickcheck_rtl_unrolls_counted_loops_inside_a_mapped_helper() -> Result<(), ExecutionError> {
        let source = r#"
fn advance(x: u8) -> u8 {
    for (i, a) in u8:0..u8:3 { a + x + i }(u8:1)
}
block sample(clk, words: u8[2]) -> u8[2] {
    reg q: u8[2];
    q := map(words, advance);
    q
}
"#;
        let package = compile(source, empty_package("design"), ResetBehavior::default())?;
        // The top-level map adds six nodes. Its copied callbacks and counted
        // loops must share that same allowance.
        assert_eq!(
            Simulation::new(&package, "sample", 6).err().as_deref(),
            Some("expanding calls in block 'sample' exceeds the budget of 6 additional IR nodes")
        );
        let words = IrValue::parse_typed("[bits[8]:2, bits[8]:10]").map_err(|e| e.to_string())?;
        let expected =
            IrValue::parse_typed("[bits[8]:10, bits[8]:34]").map_err(|e| e.to_string())?;
        let mut sim = Simulation::new(&package, "sample", DEFAULT_MAX_RTL_EXPANSION_NODES)?;
        sim.reset_trial(Some(&BTreeMap::from([("q".into(), words.clone())])))?;
        assert_eq!(sim.output(0)?, words);
        sim.drive("words", &words)?;
        sim.tick()?;
        assert_eq!(sim.output(0)?, expected);
        Ok(())
    }
}
