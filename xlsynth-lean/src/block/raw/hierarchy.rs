// SPDX-License-Identifier: Apache-2.0

//! Give calls to each child's output groups explicit operands in a local
//! scheduling graph. Its wires then use the ordinary renderer and cuts.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use anyhow::{Context, Result, ensure};
use xlsynth_pir::block_invoke_inline::BlockInvokeInliner;
use xlsynth_pir::desugar_extensions::desugar_extensions_in_graph;
use xlsynth_pir::ir::{self, Block, NodePayload, NodeRef, Type};
use xlsynth_pir::ir_builder::OutputDependencies;
mod signals;

use super::{CallTargets, Segments, identifier, lean_type, source_record_value};
use crate::block::{BlockContext, library_notation, raw_module};

/// Anonymous assertion IDs are package-global. Use stable block-local indices.
pub(crate) fn assertion_field(graph: &Block, r: NodeRef) -> Result<String> {
    let name = ir::node_textual_id(graph, r);
    if name == format!("assert.{}", graph.get_node(r).text_id) {
        return Ok(format!("«assert:{}»", r.index));
    }
    identifier(&name)
}

/// Use the same spelling in state, assertions and the typed interface. The
/// space distinguishes a disambiguated field from a source identifier.
pub(crate) fn instance_fields(graph: &Block) -> Result<Vec<String>> {
    if graph.instantiations.is_empty() {
        return Ok(Vec::new());
    }
    let mut taken = graph
        .registers
        .iter()
        .map(|r| identifier(&r.name))
        .collect::<Result<BTreeSet<_>>>()?;
    for (index, node) in graph.nodes.iter().enumerate() {
        if matches!(node.payload, NodePayload::Assert { .. }) {
            taken.insert(assertion_field(graph, NodeRef { index })?);
        }
    }
    graph
        .instantiations
        .iter()
        .map(|instance| {
            let field = identifier(&instance.name)?;
            if taken.contains(&field) {
                Ok(format!("«instance {}»", instance.name))
            } else {
                Ok(field)
            }
        })
        .collect()
}

/// Outputs with the same input dependencies, computed by one Lean function.
struct Group {
    inputs: BTreeSet<String>,
    ports: Vec<NodeRef>,
    order: Vec<NodeRef>,
}

/// Both ends of a call agree on the operand and result order.
fn groups(graph: &Block, deps: &OutputDependencies) -> Vec<Group> {
    let mut grouped: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for port in graph.output_ports() {
        grouped
            .entry(&deps[graph.port_name(port)])
            .or_default()
            .push(port);
    }
    // Physical tuples are right-nested. Cap their width so reading every
    // output, including unused ones, cannot take quadratic source space.
    const MAX_PORTS: usize = 16;
    let mut groups = Vec::new();
    for (inputs, ports) in grouped {
        for ports in ports.chunks(MAX_PORTS) {
            groups.push(Group {
                inputs: inputs.clone(),
                ports: ports.to_vec(),
                order: Vec::new(),
            });
        }
    }
    groups
}

type Wires = Vec<(String, NodeRef)>;

pub(super) fn helper_name(index: usize) -> String {
    format!("h{index}")
}

/// One child's wires in the parent graph and its field in the parent's records.
pub(super) struct Instance {
    name: String,
    field: String,
    child: String,
    inputs: Wires,
    outputs: Wires,
}

/// Wiring, call targets and evaluation orders for emitting one physical block.
pub(super) struct Model {
    pub(super) instances: Vec<Instance>,
    pub(super) targets: BTreeMap<String, String>,
    groups: Vec<Group>,
    common: Vec<signals::Common>,
    pub(super) order: Vec<NodeRef>,
}

/// Emit one definition with concrete imports independent of the selected top.
pub(in crate::block) fn emit_model(
    package: &ir::Package,
    graph: &Block,
    deps: &BTreeMap<String, OutputDependencies>,
    names: &BTreeMap<String, String>,
    inliner: &BlockInvokeInliner<'_>,
) -> Result<String> {
    let namespace = raw_module(&names[&graph.name]);
    let helpers = inliner
        .concrete_callees(&graph.name)
        .map_err(anyhow::Error::msg)?;
    let mut block = BlockContext::with_helpers(package, graph, helpers)?;
    let mut model = Model::connect(package, &mut block, deps, names)?;
    // A whole helper result may depend on more inputs than its selected
    // fields. Expose those fields only if they obstruct a verified schedule.
    if !model.schedule(&block.graph, &namespace) {
        // Bound expansion of nested helper DAGs even for IR without positions.
        const MAX_LOWERED_NODES: usize = 100_000;
        let mut local = inliner
            .expose_block_dependencies(&graph.name, MAX_LOWERED_NODES)
            .map_err(anyhow::Error::msg)?;
        desugar_extensions_in_graph(&mut local.graph)?;
        block.graph = Cow::Owned(local);
        model = Model::connect(package, &mut block, deps, names)?;
        ensure!(
            model.schedule(&block.graph, &namespace),
            "cannot schedule output dependencies in block {}",
            graph.name
        );
    }
    let results: Vec<_> = model
        .instances
        .iter()
        .flat_map(|i| i.inputs.iter().chain(&i.outputs))
        .map(|(_, r)| *r)
        .collect();
    let segments = Segments::for_order(&block, &model.order, &results);
    let calls = CallTargets {
        namespace: &namespace,
        checked: None,
        model: Some(&model),
        inputs: None,
    };
    let mut source = super::emit_block(&block, calls, segments.as_ref())
        .with_context(|| format!("emitting Lean model of {}", graph.name))?;
    library_notation::add_to_module(&mut source);
    Ok(source)
}

fn append(graph: &mut Block, payload: NodePayload, ty: Type) -> NodeRef {
    let index = graph.nodes.len();
    graph.nodes.push(ir::Node {
        text_id: index,
        name: None,
        payload,
        ty,
        pos: None,
    });
    NodeRef { index }
}

impl Group {
    fn ty(&self, graph: &Block) -> Type {
        Type::Tuple(
            self.ports
                .iter()
                .map(|&p| Box::new(graph.port_type(p).clone()))
                .collect(),
        )
    }
}

impl Model {
    fn connect(
        package: &ir::Package,
        block: &mut BlockContext<'_>,
        deps: &BTreeMap<String, OutputDependencies>,
        names: &BTreeMap<String, String>,
    ) -> Result<Self> {
        let mut model = Self {
            instances: Vec::new(),
            targets: BTreeMap::new(),
            groups: groups(&block.graph, &deps[&block.graph.name]),
            common: Vec::new(),
            order: Vec::new(),
        };
        // BX can rename linked functions when importing a library. Compare
        // their actual bodies and call graph under block-local names.
        let namespace = raw_module(&names[&block.graph.name]);
        for (index, helper) in block.helpers.iter().enumerate() {
            model.targets.insert(
                helper.name.clone(),
                format!("_root_.{namespace}.Helpers.{}", helper_name(index)),
            );
        }
        if block.graph.instantiations.is_empty() {
            return Ok(model);
        }
        let graph = block.graph.to_mut();
        let mut drivers = BTreeMap::new();
        let mut users = BTreeMap::new();
        for (index, node) in graph.nodes.iter().enumerate() {
            match &node.payload {
                NodePayload::InstantiationInput {
                    instantiation,
                    port_name,
                    arg,
                } => {
                    drivers.insert((instantiation.clone(), port_name.clone()), *arg);
                }
                NodePayload::InstantiationOutput {
                    instantiation,
                    port_name,
                } => {
                    users
                        .entry((instantiation.clone(), port_name.clone()))
                        .or_insert_with(Vec::new)
                        .push(NodeRef { index });
                }
                _ => {
                    // Only instance input and output nodes identify port
                    // connections. Other nodes can drive those inputs and
                    // remain in the graph for scheduling and Lean generation.
                }
            }
        }
        let declared = block.source_block;
        for (n, (instance, field)) in declared
            .instantiations
            .iter()
            .zip(instance_fields(declared)?)
            .enumerate()
        {
            ensure!(
                matches!(instance.kind, ir::InstantiationKind::Block),
                "unsupported external instance {} in {}",
                instance.name,
                graph.name
            );
            let child = package
                .get_block(&instance.block)
                .context("missing child block")?;
            let mut site = Instance {
                name: identifier(&instance.name)?,
                field,
                child: raw_module(&names[&child.name]),
                inputs: Vec::new(),
                outputs: Vec::new(),
            };
            let key = |port: &str| (instance.name.clone(), port.to_owned());
            for port in child.input_ports() {
                let name = child.port_name(port);
                let wire = drivers.get(&key(name)).with_context(|| {
                    format!("missing input {}.{name} in {}", instance.name, graph.name)
                })?;
                site.inputs.push((identifier(name)?, *wire));
            }
            let mut outputs = BTreeMap::new();
            for (g, group) in groups(child, &deps[&child.name]).iter().enumerate() {
                // Spaces rule out collision with a real XLS helper.
                let symbol = format!("instance {n} group {g}");
                model.targets.insert(
                    symbol.clone(),
                    format!("_root_.{}.signals{g} q.{}", site.child, site.field),
                );
                let args = group
                    .inputs
                    .iter()
                    .map(|name| drivers[&key(name)])
                    .collect();
                let tuple = append(
                    graph,
                    NodePayload::Invoke {
                        to_apply: symbol,
                        operands: args,
                    },
                    group.ty(child),
                );
                for (index, &port) in group.ports.iter().enumerate() {
                    let name = child.port_name(port);
                    let projection = NodePayload::TupleIndex { tuple, index };
                    // Reuse the actual wire. If no wire reads the output,
                    // still expose it to instance proofs.
                    let wire = match users.get(&key(name)) {
                        Some(refs) => {
                            for r in refs {
                                graph.nodes[r.index].payload = projection.clone();
                            }
                            refs[0]
                        }
                        None => append(graph, projection, child.port_type(port).clone()),
                    };
                    outputs.insert(name, wire);
                }
            }
            for port in child.output_ports() {
                let name = child.port_name(port);
                site.outputs.push((identifier(name)?, outputs[name]));
            }
            model.instances.push(site);
        }
        Ok(model)
    }

    pub(super) fn imports(&self, out: &mut String) -> Result<()> {
        let imports: BTreeSet<_> = self.instances.iter().map(|i| &i.child).collect();
        for child in imports {
            writeln!(out, "import {child}")?;
        }
        Ok(())
    }

    pub(super) fn extend_record(&self, fields: &mut Vec<(String, String)>, ty: &str) {
        for i in &self.instances {
            fields.push((i.field.clone(), format!("_root_.{}.{ty}", i.child)));
        }
    }

    /// Return the local result and actual wires from the same equations.
    pub(super) fn wiring_record(&self, out: &mut String) -> Result<()> {
        out.push_str("structure Wiring where\n  result : Evaluation\n");
        for (n, i) in self.instances.iter().enumerate() {
            writeln!(out, "  input{n} : _root_.{}.Input", i.child)?;
            writeln!(out, "  output{n} : _root_.{}.Output", i.child)?;
        }
        out.push('\n');
        Ok(())
    }

    pub(super) fn bind_instances(
        &self,
        out: &mut String,
        next: &mut Vec<(String, String)>,
        checks: &mut Vec<(String, String)>,
        value: impl Fn(NodeRef) -> Result<String>,
    ) -> Result<()> {
        let record = |wires: &Wires| -> Result<String> {
            let fields = wires
                .iter()
                .map(|(name, r)| Ok((name.clone(), value(*r)?)))
                .collect::<Result<Vec<_>>>()?;
            Ok(source_record_value(&fields))
        };
        for (n, i) in self.instances.iter().enumerate() {
            let child = &i.child;
            writeln!(
                out,
                "  let input{n} : _root_.{child}.Input := {}",
                record(&i.inputs)?
            )?;
            writeln!(
                out,
                "  let output{n} : _root_.{child}.Output := {}",
                record(&i.outputs)?
            )?;
            writeln!(
                out,
                "  let child{n} := _root_.{child}.eval q.{} input{n}",
                i.field
            )?;
            next.push((i.field.clone(), format!("child{n}.next")));
            checks.push((i.field.clone(), format!("child{n}.assertions")));
        }
        Ok(())
    }

    pub(super) fn wiring_value(&self, out: &mut String) -> Result<()> {
        out.push_str("  { result");
        for n in 0..self.instances.len() {
            write!(out, ", input{n}, output{n}")?;
        }
        out.push_str(
            " }\n\ndef eval (q : State) (x : Input) : Evaluation := (connect q x).result\n\n",
        );
        Ok(())
    }

    pub(super) fn checks_hold(&self, out: &mut String, mut holds: String) -> Result<()> {
        for i in self.instances.iter().rev() {
            holds = format!(
                "L.And (_root_.{}.checksHold checks.{}) ({holds})",
                i.child, i.field
            );
        }
        writeln!(
            out,
            "def checksHold (checks : Assertions) : Prop := {holds}\n"
        )?;
        out.push_str(
            "def assertionsHold (q : State) (x : Input) : Prop := checksHold (assertions q x)\n\n",
        );
        Ok(())
    }

    pub(super) fn instance_proofs(&self, out: &mut String) -> Result<()> {
        for (n, i) in self.instances.iter().enumerate() {
            let name = &i.name;
            let field = &i.field;
            let child = format!("_root_.{}", i.child);
            write!(
                out,
                r#"namespace Instances.{name}

def input (q : State) (x : Input) : {child}.Input := (connect q x).input{n}
def output (q : State) (x : Input) : {child}.Output := (connect q x).output{n}

theorem step_eq (q : State) (x : Input) :
    (step q x).{field} = {child}.step q.{field} (input q x) := rfl

theorem output_eq (q : State) (x : Input) :
    output q x = {child}.observe q.{field} (input q x) :=
  {child}.signals_eq q.{field} (input q x)

theorem assertions_eq (q : State) (x : Input) :
    (assertions q x).{field} = {child}.assertions q.{field} (input q x) := rfl

"#
            )?;
            writeln!(out, "end Instances.{name}\n")?;
        }
        Ok(())
    }
}
