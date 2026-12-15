// SPDX-License-Identifier: Apache-2.0

//! Run Lean block traces and unpack each clock's outputs and next state in IR
//! declaration order.

use std::{collections::BTreeMap, ffi::OsString, fmt::Write, fs, path::Path};

use anyhow::{Context, Result, ensure};
use xlsynth_ir_value::IrValue;
use xlsynth_pir::ir::{Block, NodeGraph, NodePayload, NodeRef, Package, Type, node_textual_id};
use xlsynth_pir::ir_value_utils::ir_value_from_lsb0_bits_with_layout;

use super::{LeanEvaluator, run_lean_process};
use crate::block::{self, identifier, source_record_value};
use crate::local_expr::{LocalRenderer, bit_width, write_elaboration_limits};

/// The outputs and assertions observed before the edge and registers after it.
#[derive(Debug, PartialEq, Eq)]
pub struct BlockCycleResult {
    /// Output values in block port declaration order.
    pub outputs: Vec<IrValue>,
    /// Updated local registers, then the registers of each child subtree,
    /// in declaration order. Matches
    /// `xlsynth_pir::block_eval::BlockEvaluator::registers`.
    pub next_state: Vec<IrValue>,
    /// Whether each assertion held. A key contains the original instance
    /// names, from the top down, followed by the assertion's IR node name
    /// (or `assert.<id>` for an unnamed node). A top-level key has one element.
    /// Segments are separate so a dot in a source name is unambiguous.
    pub assertions: BTreeMap<Vec<String>, bool>,
}

impl LeanEvaluator {
    /// Evaluates a verified block for one clock per input vector.
    ///
    /// Supply `initial_state` in the order of `BlockCycleResult::next_state`
    /// and each input vector in data port order. Values must have their
    /// declared PIR types. For example, passing a tuple of two bits to an array
    /// port of type `bits[1][2]` fails even though both values occupy two bits.
    /// Each result contains the outputs computed from that clock's inputs and
    /// starting state, plus the register values carried into the next clock.
    /// Assertion failures remain observable and do not stop the trace.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid field counts or types, or if emitting the
    /// block, running Lean, or decoding its trace fails.
    pub fn eval_block_trace(
        &self,
        package: &Package,
        block: &Block,
        initial_state: &[IrValue],
        inputs: &[Vec<IrValue>],
    ) -> Result<Vec<BlockCycleResult>> {
        let (module, mut source, files) = if block.instantiations.is_empty() {
            // A standalone model and its driver need only one Lean invocation.
            (
                "XlsBlock".to_owned(),
                block::emit(package, block)?,
                Vec::new(),
            )
        } else {
            let bundle = block::emit_project(package, block)?;
            let module = block::raw_module(&block.name);
            let source = format!("import {module}\n");
            (module, source, bundle.files)
        };
        let ports = |port| (block.port_name(port), block.port_type(port));
        let input_fields = trace_fields(block.input_ports().map(ports))?;
        let outputs = trace_fields(block.output_ports().map(ports))?;
        let mut layout = TraceLayout::default();
        let state = layout
            .state_record(package, block, initial_state, &[], "")
            .context("initial registers")?;
        let TraceLayout {
            registers,
            assertions,
            graphs,
        } = layout;
        ensure!(
            initial_state.len() == registers.len(),
            "initial registers: expected {} values, got {}",
            registers.len(),
            initial_state.len()
        );
        // Packed instances for register types may occur only in descendants.
        write_elaboration_limits(&mut source, graphs.into_values());
        writeln!(source, "\ndef main : IO Unit := do")?;
        writeln!(source, "  let mut q : {module}.State := {state}")?;
        writeln!(source, "  let xs : List {module}.Input := [")?;
        for (cycle, values) in inputs.iter().enumerate() {
            let input = input_record(&input_fields, values)
                .with_context(|| format!("block inputs at cycle {cycle}"))?;
            writeln!(source, "    {input},")?;
        }
        writeln!(
            source,
            r#"  ]
  let out ← IO.FS.Handle.mk "trace.txt" .write
  for x in xs do
    let e := {module}.eval q x
    q := e.next"#,
        )?;
        // Frame each cycle independently of Lean diagnostic output. Decimal
        // naturals round-trip without imposing a machine-word width limit.
        let projections = outputs
            .iter()
            .map(|(field, _)| {
                format!("toString (_root_.XlsynthLean.IR.Packed.pack e.output.{field})")
            })
            .chain(registers.iter().map(|(field, _)| {
                format!("toString (_root_.XlsynthLean.IR.Packed.pack e.next.{field})")
            }))
            .chain(
                assertions
                    .values()
                    .map(|field| format!("toString e.assertions.{field}")),
            )
            .collect::<Vec<_>>()
            .join(", ");
        writeln!(
            source,
            "    out.putStrLn (String.intercalate \",\" [{projections}])"
        )?;

        let work = tempfile::tempdir()?;
        let roots = [work.path(), self.support_root.path()];
        for (name, model) in files {
            let path = Path::new(&name);
            crate::support::write_file(work.path(), path, model.as_bytes())?;
            run_lean_process(
                &self.lean_executable,
                work.path(),
                &roots,
                "block model compilation",
                &[
                    OsString::from("-o"),
                    path.with_extension("olean").into_os_string(),
                    name.into(),
                ],
            )?;
        }
        crate::support::write_file(work.path(), Path::new("RunBlock.lean"), source.as_bytes())?;
        run_lean_process(
            &self.lean_executable,
            work.path(),
            &roots,
            "block trace evaluation",
            &[OsString::from("--run"), OsString::from("RunBlock.lean")],
        )?;
        let trace = fs::read_to_string(work.path().join("trace.txt"))
            .context("reading Lean block trace")?;
        ensure!(
            trace.lines().count() == inputs.len(),
            "wrong number of Lean block cycles"
        );
        trace
            .lines()
            .map(|line| {
                let fields: Vec<_> = if line.is_empty() {
                    Vec::new()
                } else {
                    line.split(',').collect()
                };
                ensure!(
                    fields.len() == outputs.len() + registers.len() + assertions.len(),
                    "wrong number of Lean block result fields"
                );
                let (fields, checks) = fields.split_at(outputs.len() + registers.len());
                let mut values = outputs
                    .iter()
                    .chain(&registers)
                    .zip(fields)
                    .map(|((name, ty), value)| {
                        decode_field(ty, value).with_context(|| format!("Lean result for {name}"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let next_state = values.split_off(outputs.len());
                Ok(BlockCycleResult {
                    outputs: values,
                    next_state,
                    assertions: assertions
                        .keys()
                        .zip(checks)
                        .map(|(site, value)| {
                            let holds = value
                                .parse()
                                .with_context(|| format!("Lean assertion {site:?}"))?;
                            Ok((site.clone(), holds))
                        })
                        .collect::<Result<_>>()?,
                })
            })
            .collect()
    }
}

/// Flattened projections into the model's nested State and Assertions records.
#[derive(Default)]
struct TraceLayout<'a> {
    registers: Vec<(String, &'a Type)>,
    assertions: BTreeMap<Vec<String>, String>,
    graphs: BTreeMap<&'a str, &'a NodeGraph>,
}

impl<'a> TraceLayout<'a> {
    /// Construct the initial state and register projections in the same walk
    /// so a supplied value and its successor occupy the same slot.
    fn state_record(
        &mut self,
        package: &'a Package,
        block: &'a Block,
        values: &[IrValue],
        path: &[String],
        prefix: &str,
    ) -> Result<String> {
        self.graphs.insert(&block.name, &block.graph);
        let mut fields = Vec::new();
        for reg in &block.registers {
            let field = identifier(&reg.name)?;
            let projection = format!("{prefix}{field}");
            let value = values
                .get(self.registers.len())
                .with_context(|| format!("missing value for {projection}"))?;
            fields.push((field, input_literal(&projection, &reg.ty, value)?));
            self.registers.push((projection, &reg.ty));
        }
        for (index, node) in block.nodes.iter().enumerate() {
            if matches!(node.payload, NodePayload::Assert { .. }) {
                let reference = NodeRef { index };
                let name = node_textual_id(block, reference);
                let field = if path.is_empty() && block.instantiations.is_empty() {
                    identifier(&name)?
                } else {
                    block::assertion_field(block, reference)?
                };
                let mut site = path.to_vec();
                site.push(name);
                self.assertions.insert(site, format!("{prefix}{field}"));
            }
        }
        for (instance, field) in block
            .instantiations
            .iter()
            .zip(block::instance_fields(block)?)
        {
            let child = package
                .get_block(&instance.block)
                .with_context(|| format!("missing block {}", instance.block))?;
            let mut child_path = path.to_vec();
            child_path.push(instance.name.clone());
            let state = self.state_record(
                package,
                child,
                values,
                &child_path,
                &format!("{prefix}{field}."),
            )?;
            fields.push((field, state));
        }
        Ok(source_record_value(&fields))
    }
}

/// Pairs Lean field names with their PIR types in declaration order.
fn trace_fields<'a>(
    fields: impl Iterator<Item = (&'a str, &'a Type)>,
) -> Result<Vec<(String, &'a Type)>> {
    fields
        .map(|(name, ty)| Ok((identifier(name)?, ty)))
        .collect()
}

/// Restores the PIR shape of a field printed by Lean's `Packed` instance.
///
/// The decimal field carries no type information. The PIR layout determines
/// how to divide its bits among array elements and tuple members, including
/// members that occupy zero bits.
fn decode_field(ty: &Type, value: &str) -> Result<IrValue> {
    let width = bit_width(ty).map_err(anyhow::Error::msg)?;
    let packed = IrValue::parse_typed(&format!("bits[{width}]:{value}"))?;
    if matches!(ty, Type::Bits(_)) {
        return Ok(packed);
    }
    let bits = packed.as_bits()?;
    let flat = (0..width)
        .map(|i| bits.get_bit(i))
        .collect::<Result<Vec<_>, _>>()?;
    ir_value_from_lsb0_bits_with_layout(ty, &flat).map_err(anyhow::Error::msg)
}

/// Build a Lean input literal from IR values in declaration order.
///
/// Check each physical type before printing. Records with a generated-name
/// collision bind values positionally.
fn input_record(fields: &[(String, &Type)], values: &[IrValue]) -> Result<String> {
    ensure!(
        fields.len() == values.len(),
        "expected {} values, got {}",
        fields.len(),
        values.len()
    );
    let literals = fields
        .iter()
        .zip(values)
        .map(|((name, ty), value)| Ok((name.clone(), input_literal(name, ty, value)?)))
        .collect::<Result<Vec<_>>>()?;
    Ok(source_record_value(&literals))
}

/// Render an exactly typed value outside the model namespace.
fn input_literal(name: &str, ty: &Type, value: &IrValue) -> Result<String> {
    let actual = value.type_();
    ensure!(&actual == ty, "expected {ty} for {name}, got {actual}");
    Ok(LocalRenderer::Function.literal(value))
}
