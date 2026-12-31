// SPDX-License-Identifier: Apache-2.0

//! Expand function calls in blocks and standalone functions.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::ops::DerefMut;

use crate::IrValue;
use crate::ir::{
    Block, Fn, Node, NodeGraph, NodePayload, NodeRef, Package, PackageMember, Type, Unop,
};
use crate::ir_rebase_ids::package_max_emitted_node_id;
use crate::ir_utils::{
    allocate_node_id, callees_in_node_order, compact_and_toposort_in_place, remap_payload_with,
};
use crate::ir_verify::{
    verify_cycles_in_hierarchies_with_inouts, verify_package, verify_package_structure,
};

// Deep chains can copy an ever-growing call stack into every intermediate
// invoke. Bound provenance separately from the ordinary node expansion budget.
pub(crate) const MAX_INLINE_SOURCE_POSITIONS: usize = 1_000_000;

/// Inlines ordinary calls in every block, retaining the package's functions,
/// block hierarchy, and register boundaries. Checks hierarchy dependencies
/// after expansion so an ignored argument cannot introduce a spurious cycle.
pub fn inline_block_invokes_in_package(package: Package) -> Result<Package, String> {
    let block_names: Vec<_> = package
        .members
        .iter()
        .filter_map(|member| match member {
            PackageMember::Block(block) => Some(block.name.clone()),
            PackageMember::Function(_) => None,
        })
        .collect();
    inline_block_invokes_in_blocks(package, &block_names)
}

/// Inlines calls in the named blocks in order, then verifies the entire
/// package. Unselected blocks can still contain invokes.
pub fn inline_block_invokes_in_blocks(
    package: Package,
    block_names: &[String],
) -> Result<Package, String> {
    let blocks = block_names.iter().map(|name| (name.as_str(), 1));
    inline_calls_in_blocks(package, blocks, None)
}

/// Inlines invokes, maps and counted loops, charging each added node for every
/// copy of its block in the consumer's RTL representation. Zero-copy blocks
/// are models used for dependency analysis and need only invoke inlining.
pub fn inline_block_calls_with_unrolling(
    package: Package,
    block_copies: &[(String, usize)],
    max_added_nodes: usize,
) -> Result<Package, String> {
    let blocks = block_copies
        .iter()
        .map(|(name, copies)| (name.as_str(), *copies));
    inline_calls_in_blocks(package, blocks, Some(max_added_nodes))
}

/// Expands each block definition once and verifies the resulting package.
fn inline_calls_in_blocks<'a>(
    mut package: Package,
    blocks: impl Iterator<Item = (&'a str, usize)>,
    mut unrolling_budget: Option<usize>,
) -> Result<Package, String> {
    verify_package_structure(&package).map_err(|error| error.to_string())?;
    let mut inliner = BlockInvokeInliner::from_verified_package(&package);
    let mut replacements = Vec::new();
    for (name, copies) in blocks {
        let block = if let Some(remaining) = &mut unrolling_budget
            && copies > 0
        {
            // Each appended node consumes one fresh ID. Dividing by the copy
            // count ensures the charge will fit in the remaining budget.
            let previous_id = inliner.last_id;
            let block = inliner.inline_block_with_unrolling(name, *remaining / copies)?;
            *remaining -= (inliner.last_id - previous_id) * copies;
            block
        } else {
            inliner.inline_block(name)?
        };
        if let Cow::Owned(block) = block {
            replacements.push((inliner.blocks[name].0, block));
        }
    }
    if !replacements.is_empty() {
        for (index, block) in replacements {
            package.members[index] = PackageMember::Block(block);
        }
        verify_package_structure(&package).map_err(|error| error.to_string())?;
    }
    verify_cycles_in_hierarchies_with_inouts(&package).map_err(|error| error.to_string())?;
    Ok(package)
}

/// Resolves calls against one verified package and allocates fresh IDs across
/// its expanded functions and blocks.
pub struct BlockInvokeInliner<'a> {
    /// Foreign functions have no inlineable implementation.
    functions: HashMap<&'a str, Option<&'a Fn>>,
    blocks: HashMap<&'a str, (usize, &'a Block)>,
    last_id: usize,
}

/// Select direct and transitive targets and track renamed assertion sites.
struct CallFilter<'a> {
    select: &'a dyn std::ops::Fn(&str) -> bool,
    on_assertion: &'a mut dyn FnMut(&str, &str),
}

impl<'a> BlockInvokeInliner<'a> {
    /// Verifies the package, including callee signatures and the absence of
    /// recursive calls.
    pub fn new(package: &'a Package) -> Result<Self, String> {
        verify_package(package).map_err(|error| error.to_string())?;
        Ok(Self::from_verified_package(package))
    }

    /// Indexes callees after verification has established valid call targets
    /// and IDs.
    fn from_verified_package(package: &'a Package) -> Self {
        let mut functions = HashMap::new();
        let mut blocks = HashMap::new();
        for (index, member) in package.members.iter().enumerate() {
            match member {
                PackageMember::Function(function) => {
                    let foreign = function.ffi_proto().is_some();
                    functions.insert(function.name.as_str(), (!foreign).then_some(function));
                }
                PackageMember::Block(block) => {
                    blocks.insert(block.name.as_str(), (index, block));
                }
            }
        }
        Self {
            functions,
            blocks,
            last_id: package_max_emitted_node_id(package),
        }
    }

    /// Inlines the callee at each `invoke` node, borrowing the original block
    /// when it has none. Foreign functions require explicit extern instances.
    /// Block instances, maps, and counted loops retain their IR representation.
    pub fn inline_block(&mut self, name: &str) -> Result<Cow<'a, Block>, String> {
        self.expand_calls(
            name,
            None,
            CallFilter {
                select: &|_| true,
                on_assertion: &mut |_, _| {},
            },
        )
    }

    /// Also expands maps and counted loops, including those in nested callees.
    /// The budget bounds the total number of IR nodes added to this block.
    pub fn inline_block_with_unrolling(
        &mut self,
        name: &str,
        max_added_nodes: usize,
    ) -> Result<Cow<'a, Block>, String> {
        self.inline_block_where(name, max_added_nodes, |_| true, |_, _| {})
    }

    /// Expand only calls whose target passes `select`, including maps and
    /// loops. Unselected calls remain intact even in newly copied bodies.
    /// Each copied assertion reports its original and call-scoped labels.
    pub fn inline_block_where(
        &mut self,
        name: &str,
        max_added_nodes: usize,
        select: impl std::ops::Fn(&str) -> bool,
        mut on_assertion: impl FnMut(&str, &str),
    ) -> Result<Cow<'a, Block>, String> {
        self.expand_calls(
            name,
            Some(max_added_nodes),
            CallFilter {
                select: &select,
                on_assertion: &mut on_assertion,
            },
        )
    }

    /// Like [Self::inline_block_where], but expand calls in a function.
    pub fn inline_function_where(
        &mut self,
        name: &str,
        max_added_nodes: usize,
        select: impl std::ops::Fn(&str) -> bool,
    ) -> Result<Cow<'a, Fn>, String> {
        self.expand_function_calls(name, Some(max_added_nodes), select)
    }

    /// Expands ordinary invokes in a function. Supplying an unrolling budget
    /// also expands maps and counted loops, as for blocks.
    pub(crate) fn inline_function(
        &mut self,
        name: &str,
        unrolling_budget: Option<usize>,
    ) -> Result<Cow<'a, Fn>, String> {
        self.expand_function_calls(name, unrolling_budget, |_| true)
    }

    fn expand_function_calls(
        &mut self,
        name: &str,
        unrolling_budget: Option<usize>,
        select: impl std::ops::Fn(&str) -> bool,
    ) -> Result<Cow<'a, Fn>, String> {
        let function = self
            .functions
            .get(name)
            .ok_or_else(|| format!("function '{name}' not found"))?
            .ok_or_else(|| format!("cannot expand foreign function '{name}'"))?;
        let mut last_id = self.last_id;
        let mut expanded = self.append_calls(
            function,
            unrolling_budget,
            &mut last_id,
            "function",
            |f| f.occupied_node_names(),
            CallFilter {
                select: &select,
                on_assertion: &mut |_, _| {},
            },
        )?;
        if let Cow::Owned(f) = &mut expanded {
            compact_and_toposort_in_place(f)?;
            forward_tuple_projections(&mut f.nodes);
        }
        self.last_id = last_id;
        Ok(expanded)
    }

    /// Find concrete callees in dependency order, visiting siblings in
    /// first-use order. A linker can rename a symbol without changing this
    /// order. Reject foreign implementations even through nested calls.
    pub fn concrete_callees(&self, name: &str) -> Result<Vec<&'a Fn>, String> {
        let roots: Vec<_> = callees_in_node_order(self.block(name)?).collect();
        crate::call_graph::visit_functions(
            &roots,
            |target| {
                self.functions[target]
                    .ok_or_else(|| format!("block '{name}' invokes foreign function '{target}'"))
            },
            |f| callees_in_node_order(f),
        )
    }

    fn block(&self, name: &str) -> Result<&'a Block, String> {
        self.blocks
            .get(name)
            .map(|&(_, block)| block)
            .ok_or_else(|| format!("block '{name}' not found"))
    }

    fn expand_calls(
        &mut self,
        name: &str,
        unrolling_budget: Option<usize>,
        filter: CallFilter<'_>,
    ) -> Result<Cow<'a, Block>, String> {
        let mut last_id = self.last_id;
        let mut expanded = self.append_calls(
            self.block(name)?,
            unrolling_budget,
            &mut last_id,
            "block",
            Block::occupied_names,
            filter,
        )?;
        if let Cow::Owned(block) = &mut expanded {
            block.compact_and_toposort()?;
            forward_tuple_projections(&mut block.nodes);
        }
        self.last_id = last_id;
        Ok(expanded)
    }

    /// Appends callee bodies before the caller restores topological order.
    /// A budget also enables expansion of maps and counted loops.
    fn append_calls<G: Clone + DerefMut<Target = NodeGraph>>(
        &self,
        original: &'a G,
        unrolling_budget: Option<usize>,
        last_id: &mut usize,
        kind: &str,
        occupied_names: fn(&G) -> HashSet<String>,
        filter: CallFilter<'_>,
    ) -> Result<Cow<'a, G>, String> {
        let name = &original.name;
        let is_expandable = |node: &Node| {
            (unrolling_budget.is_some() || matches!(node.payload, NodePayload::Invoke { .. }))
                && node.payload.callee_name().is_some_and(filter.select)
        };
        let Some(mut index) = original.nodes.iter().position(is_expandable) else {
            return Ok(Cow::Borrowed(original));
        };
        let mut expanded = original.clone();
        let mut names = occupied_names(original);
        let mut source_positions = 0;
        // Appended callees may contain further calls. Visit each node once.
        while index < expanded.nodes.len() {
            if !is_expandable(&expanded.nodes[index]) {
                index += 1;
                continue;
            }
            let call = expanded.nodes[index].clone();
            let (target, iteration_nodes) = match &call.payload {
                NodePayload::Invoke { to_apply, .. } => (to_apply, None),
                NodePayload::Map { to_apply, .. } => {
                    let Type::Array(layout) = &call.ty else {
                        unreachable!("verified map type");
                    };
                    // Index literal, array read, callback invoke.
                    let additional = layout
                        .element_count
                        .checked_mul(3)
                        .ok_or("map expansion size overflow")?;
                    (to_apply, Some(additional))
                }
                NodePayload::CountedFor {
                    body, trip_count, ..
                } => {
                    // Induction literal and body invoke.
                    let additional = trip_count
                        .checked_mul(2)
                        .ok_or("counted_for expansion size overflow")?;
                    (body, Some(additional))
                }
                _ => unreachable!("filtered to expandable calls"),
            };
            let Some(function) = self.functions[target.as_str()] else {
                return Err(format!(
                    "{kind} '{name}' invokes foreign function '{target}'; use an extern instantiation to preserve its implementation"
                ));
            };
            // Newly added invokes and their nested bodies are visited by this
            // same traversal. An invoke copies neither parameters nor nil.
            let addition =
                iteration_nodes.unwrap_or(function.nodes.len() - function.params.len() - 1);
            if let Some(limit) = unrolling_budget
                && addition > limit.saturating_sub(expanded.nodes.len() - original.nodes.len())
            {
                return Err(format!(
                    "expanding calls in {kind} '{name}' exceeds the budget of {limit} additional IR nodes"
                ));
            }
            let replacement = if let NodePayload::Invoke { operands, .. } = &call.payload {
                let result = copy_callee(
                    function,
                    operands,
                    &call,
                    &mut expanded.nodes,
                    &mut names,
                    last_id,
                    InlineOrigins {
                        source_positions: &mut source_positions,
                        on_assertion: filter.on_assertion,
                    },
                )?;
                NodePayload::Unop(Unop::Identity, result)
            } else {
                expand_iterations(&call, function, &mut expanded.nodes, last_id)?
            };
            expanded.nodes[index].replace_payload(replacement);
            index += 1;
        }
        Ok(Cow::Owned(expanded))
    }
}

/// Connects projections of constructed tuples directly to their selected field.
fn forward_tuple_projections(nodes: &mut [Node]) {
    // Inlining wraps each call result in an identity. Remember the source
    // behind each identity so nested projections resolve in a single pass
    // over the operand-before-user order.
    let mut sources: Vec<NodeRef> = Vec::with_capacity(nodes.len());
    for index in 0..nodes.len() {
        let source = match nodes[index].payload {
            NodePayload::Unop(Unop::Identity, arg) => sources[arg.index],
            NodePayload::TupleIndex {
                tuple,
                index: field,
            } => {
                let tuple = sources[tuple.index];
                if let NodePayload::Tuple(fields) = &nodes[tuple.index].payload {
                    let selected = fields[field];
                    nodes[index].replace_payload(NodePayload::Unop(Unop::Identity, selected));
                    sources[selected.index]
                } else {
                    NodeRef { index }
                }
            }
            _ => NodeRef { index },
        };
        sources.push(source);
    }
}

/// Builds the constant induction variable or array index of an unrolled call.
fn index_literal(index: usize, width: usize) -> Result<NodePayload, String> {
    let index = u64::try_from(index).map_err(|e| e.to_string())?;
    IrValue::make_ubits(width, index)
        .map(NodePayload::Literal)
        .map_err(|e| e.to_string())
}

/// Unrolls a verified map or counted_for by appending one ordinary invoke per
/// iteration. The returned payload replaces the original operation. Callers
/// bound the expansion before calling (three nodes per map element or two
/// per loop iteration) and provide the package's last allocated node ID.
pub fn expand_iterations(
    call: &Node,
    function: &Fn,
    nodes: &mut Vec<Node>,
    last_id: &mut usize,
) -> Result<NodePayload, String> {
    let mut append = |ty: Type, payload: NodePayload| {
        let index = nodes.len();
        nodes.push(Node {
            text_id: allocate_node_id(last_id),
            ty,
            payload,
            name: None,
            pos: call.pos.clone(),
        });
        NodeRef { index }
    };
    let invoke = |operands| NodePayload::Invoke {
        to_apply: function.name.clone(),
        operands,
    };
    match &call.payload {
        NodePayload::Map { array, .. } => {
            let Type::Array(layout) = &call.ty else {
                unreachable!("verified map type");
            };
            let index_width = crate::math::ceil_log2(layout.element_count).max(1);
            let mut values = Vec::with_capacity(layout.element_count);
            for i in 0..layout.element_count {
                let index = append(Type::Bits(index_width), index_literal(i, index_width)?);
                let element = append(
                    function.get_param(0).ty.clone(),
                    NodePayload::ArrayIndex {
                        array: *array,
                        indices: vec![index],
                        assumed_in_bounds: true,
                    },
                );
                values.push(append(function.ret_ty.clone(), invoke(vec![element])));
            }
            Ok(NodePayload::Array(values))
        }
        NodePayload::CountedFor {
            init,
            trip_count,
            stride,
            invariant_args,
            ..
        } => {
            let Type::Bits(width) = function.get_param(0).ty else {
                unreachable!("verified induction type");
            };
            let mut carry = *init;
            for i in 0..*trip_count {
                let induction = i
                    .checked_mul(*stride)
                    .ok_or("counted_for induction overflow")?;
                let index = append(Type::Bits(width), index_literal(induction, width)?);
                let mut operands = Vec::with_capacity(2 + invariant_args.len());
                operands.extend([index, carry]);
                operands.extend(invariant_args);
                carry = append(function.ret_ty.clone(), invoke(operands));
            }
            Ok(NodePayload::Unop(Unop::Identity, carry))
        }
        _ => unreachable!("unrolling a map or counted_for"),
    }
}

/// Merge the callee and call-site positions in stable order.
fn merge_positions(
    source: Option<&[crate::ir::Pos]>,
    call: Option<&[crate::ir::Pos]>,
) -> Vec<crate::ir::Pos> {
    let mut seen = HashSet::new();
    source
        .into_iter()
        .flatten()
        .chain(call.into_iter().flatten())
        .filter(|pos| seen.insert((*pos).clone()))
        .cloned()
        .collect()
}

/// Source-position budget and assertion provenance of a copied body.
pub(crate) struct InlineOrigins<'a> {
    pub source_positions: &'a mut usize,
    pub on_assertion: &'a mut dyn FnMut(&str, &str),
}

/// Copies the complete body, including effects whose tokens are outside the
/// return cone.
pub(crate) fn copy_callee(
    function: &Fn,
    operands: &[NodeRef],
    call: &Node,
    nodes: &mut Vec<Node>,
    names: &mut HashSet<String>,
    last_id: &mut usize,
    origins: InlineOrigins<'_>,
) -> Result<NodeRef, String> {
    let source_positions = origins.source_positions;
    let call_id = call.text_id;
    append_callee_body(function, operands, nodes, last_id, |source, copy| {
        if let NodePayload::Assert { label, .. } | NodePayload::Cover { label, .. } =
            &mut copy.payload
            && !label.is_empty()
        {
            *label = call_scoped_name(names, call_id, label);
            if let NodePayload::Assert {
                label: original, ..
            } = &source.payload
            {
                (origins.on_assertion)(original, label);
            }
        }
        let positions = merge_positions(source.pos.as_deref(), call.pos.as_deref());
        *source_positions = source_positions
            .checked_add(positions.len())
            .filter(|&count| count <= MAX_INLINE_SOURCE_POSITIONS)
            .ok_or("inlining calls exceeds the source-position budget")?;
        copy.name = source
            .name
            .as_ref()
            .map(|name| call_scoped_name(names, call_id, name));
        copy.pos = (!positions.is_empty()).then_some(positions);
        Ok(())
    })
}

/// Append a verified callee in dependency order and return the reference to
/// its result, which may be an actual argument. The caller supplies matching
/// operands and a fresh ID range. Copies start anonymous, so a consumer that
/// emits IR can qualify names, labels and positions in the callback while an
/// evaluator can avoid accumulating a call stack on every copied node.
pub fn append_callee_body(
    function: &Fn,
    operands: &[NodeRef],
    nodes: &mut Vec<Node>,
    last_id: &mut usize,
    annotate: impl FnMut(&Node, &mut Node) -> Result<(), String>,
) -> Result<NodeRef, String> {
    append_callee_body_with_ids(
        function,
        operands,
        nodes,
        || allocate_node_id(last_id),
        annotate,
    )
}

/// Evaluation graphs fill ID gaps to keep projected nodes disjoint from
/// original function sites, even if the package already uses `usize::MAX`.
pub(crate) fn append_callee_body_with_ids(
    function: &Fn,
    operands: &[NodeRef],
    nodes: &mut Vec<Node>,
    mut fresh_id: impl FnMut() -> usize,
    mut annotate: impl FnMut(&Node, &mut Node) -> Result<(), String>,
) -> Result<NodeRef, String> {
    // Bind parameters first, including when the callee returns one directly.
    let mut mapping = vec![NodeRef { index: 0 }; function.nodes.len()];
    for (&parameter, &actual) in function.params.iter().zip(operands) {
        mapping[parameter.index] = actual;
    }
    // Verification guarantees that each operand already has a destination.
    for (index, source) in function
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, node)| !matches!(node.payload, NodePayload::Nil | NodePayload::Param))
    {
        mapping[index] = NodeRef { index: nodes.len() };
        let mut copy = Node {
            text_id: fresh_id(),
            name: None,
            ty: source.ty.clone(),
            payload: remap_payload_with(&source.payload, |(_, arg)| mapping[arg.index]),
            pos: None,
        };
        annotate(source, &mut copy)?;
        nodes.push(copy);
    }
    Ok(mapping[function
        .ret_node_ref
        .expect("verified function has a return node")
        .index])
}

/// Qualifies local names by the unique call site, including labels that will
/// become RTL identifiers.
fn call_scoped_name(names: &mut HashSet<String>, call_id: usize, local: &str) -> String {
    let local = local.replace(|c: char| !c.is_ascii_alphanumeric() && c != '_', "_");
    let base = format!("invoke_{call_id}_{local}");
    let mut candidate = base.clone();
    let mut suffix = 0;
    while !names.insert(candidate.clone()) {
        suffix += 1;
        candidate = format!("{base}__{suffix}");
    }
    candidate
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_transition::lower_block_transition;
    use crate::ir_eval::{FnEvalResult, eval_fn_in_package};
    use crate::ir_parser::Parser;

    #[test]
    fn nested_tuple_projections_forward_inlined_fields_and_preserve_metadata() {
        let source = r#"package projections
file_number 0 "projections.x"

fn wrap(x: bits[8] id=1, y: bits[8] id=2) -> ((bits[8], bits[8]), bits[8]) {
  pair: (bits[8], bits[8]) = tuple(x, y, id=3)
  ret result: ((bits[8], bits[8]), bits[8]) = tuple(pair, x, id=4)
}

top block sample(data: (bits[8], bits[8]), output: bits[8]) {
  data: (bits[8], bits[8]) = input_port(name=data, id=5)
  left: bits[8] = tuple_index(data, index=0, id=6)
  right: bits[8] = tuple_index(data, index=1, id=7)
  call: ((bits[8], bits[8]), bits[8]) = invoke(left, right, to_apply=wrap, id=8)
  nested: (bits[8], bits[8]) = tuple_index(call, index=0, id=9)
  selected: bits[8] = tuple_index(nested, index=1, id=10, pos=[(0,8,12)])
  output: () = output_port(selected, name=output, id=11)
}
"#;
        let mut package = Parser::new(source).parse_and_verify_package().unwrap();
        let block = package.get_block_mut("sample").unwrap();
        let nested = block.nodes.iter_mut().find(|n| n.text_id == 9).unwrap();
        nested.name = Some("tuple_index.9".to_string());
        let selected = block.nodes.iter().find(|n| n.text_id == 10).unwrap();
        let position = selected.pos.clone();

        let package = inline_block_invokes_in_package(package).unwrap();
        let block = package.get_top_block().unwrap();
        let nested = block.nodes.iter().find(|n| n.text_id == 9).unwrap();
        assert!(matches!(
            nested.payload,
            NodePayload::Unop(Unop::Identity, _)
        ));
        assert_eq!(nested.name, None);
        let selected = block.nodes.iter().find(|n| n.text_id == 10).unwrap();
        assert_eq!(selected.name.as_deref(), Some("selected"));
        assert_eq!(selected.pos, position);
        let NodePayload::Unop(Unop::Identity, field) = selected.payload else {
            panic!("expected the nested projection to forward its field");
        };
        let field = block.get_node(field);
        assert_eq!(field.text_id, 7);
        assert!(matches!(
            field.payload,
            NodePayload::TupleIndex { index: 1, .. }
        ));
    }

    #[test]
    fn unrolling_keeps_zero_trip_carry_and_strided_wide_induction() -> Result<(), String> {
        let ir = r#"package iterations
fn body(i: bits[81] id=1, acc: bits[81] id=2, x: bits[81] id=3) -> bits[81] {
  biased: bits[81] = add(acc, x, id=4)
  ret updated: bits[81] = add(biased, i, id=5)
}
top block sample(init: bits[81], x: bits[81], a: bits[81], b: bits[81]) {
  init: bits[81] = input_port(name=init, id=6)
  x: bits[81] = input_port(name=x, id=7)
  empty: bits[81] = counted_for(init, trip_count=0, stride=3, body=body, invariant_args=[x], id=8)
  loop_result: bits[81] = counted_for(init, trip_count=3, stride=7, body=body, invariant_args=[x], id=9)
  a: () = output_port(empty, name=a, id=10)
  b: () = output_port(loop_result, name=b, id=11)
}
"#;
        let mut package = Parser::new(ir)
            .parse_and_validate_package()
            .map_err(|e| e.to_string())?;
        let mut inliner = BlockInvokeInliner::new(&package)?;
        let block = inliner
            .inline_block_with_unrolling("sample", 12)?
            .into_owned();
        package.replace_block("sample", block)?;
        let transition = lower_block_transition(&package, "sample")?;
        let init =
            IrValue::parse_typed("bits[81]:0x100000000000000000000").map_err(|e| e.to_string())?;
        let bias = IrValue::make_ubits(81, 5).map_err(|e| e.to_string())?;
        let FnEvalResult::Success(result) =
            eval_fn_in_package(&package, &transition.function, &[init.clone(), bias])
        else {
            panic!("expanded iterations failed");
        };
        let expected =
            IrValue::parse_typed("bits[81]:0x100000000000000000024").map_err(|e| e.to_string())?;
        assert_eq!(result.value, IrValue::make_tuple(&[init, expected]));
        Ok(())
    }

    #[test]
    fn filtered_expansion_keeps_skipped_callees_inside_selected_calls() -> Result<(), String> {
        let ir = r#"package selective
fn invert(x: bits[1] id=1) -> bits[1] {
  ret out: bits[1] = not(x, id=2)
}
fn body(i: bits[2] id=3, x: bits[1] id=4) -> bits[1] {
  ret next: bits[1] = invoke(x, to_apply=invert, id=5)
}
fn twice(x: bits[1] id=6) -> bits[1] {
  start: token = after_all(id=7)
  check: token = assert(start, x, message="failed", label="ok", id=8)
  ret result: bits[1] = counted_for(x, trip_count=2, stride=1, body=body, id=9)
}
top block sample(x: bits[1], invoke_11_ok: bits[1]) {
  x: bits[1] = input_port(name=x, id=10)
  called: bits[1] = invoke(x, to_apply=twice, id=11)
  out: () = output_port(called, name=invoke_11_ok, id=12)
}
"#;
        let package = Parser::new(ir)
            .parse_and_validate_package()
            .map_err(|e| e.to_string())?;
        let mut inliner = BlockInvokeInliner::new(&package)?;
        let select = |name: &str| name != "invert";
        assert!(matches!(
            inliner.inline_block_where("sample", 0, |_| false, |_, _| {})?,
            Cow::Borrowed(_)
        ));
        // Three copied nodes from twice, two index/invoke pairs and one inner
        // invoke per iteration. The two unselected invert bodies cost nothing.
        assert_eq!(
            inliner
                .inline_block_where("sample", 8, select, |_, _| {})
                .unwrap_err(),
            "expanding calls in block 'sample' exceeds the budget of 8 additional IR nodes"
        );
        let mut sites = Vec::new();
        let block = inliner.inline_block_where("sample", 9, select, |old, new| {
            sites.push((old.to_owned(), new.to_owned()));
        })?;
        assert_eq!(sites, [("ok".to_owned(), "invoke_11_ok__1".to_owned())]);
        let function = inliner.inline_function_where("twice", 6, select)?;
        for graph in [&block.graph, &function.graph] {
            assert_eq!(
                callees_in_node_order(graph).collect::<Vec<_>>(),
                ["invert", "invert"]
            );
        }
        Ok(())
    }

    #[test]
    fn package_stage_expands_nested_calls_in_all_blocks() {
        let ir = r#"package calls

fn seen(x: bits[1] id=1) -> bits[1] {
  event: () = cover(x, label="was_seen", id=2)
  ret x: bits[1] = param(name=x, id=1)
}

fn nested(x: bits[1] id=3) -> bits[1] {
  ret delegated: bits[1] = invoke(x, to_apply=seen, id=4)
}

block first(x: bits[1], invoke_6_was_seen: bits[1]) {
  x: bits[1] = input_port(name=x, id=5)
  called: bits[1] = invoke(x, to_apply=seen, id=6)
  out: () = output_port(called, name=invoke_6_was_seen, id=7)
}

block second(x: bits[1], out: bits[1]) {
  x: bits[1] = input_port(name=x, id=8)
  called: bits[1] = invoke(x, to_apply=nested, id=9)
  out: () = output_port(called, name=out, id=10)
}

block untouched() {
}
"#;
        let mut package = Parser::new(ir).parse_and_validate_package().unwrap();
        let call = package
            .get_block_mut("first")
            .unwrap()
            .nodes
            .iter_mut()
            .find(|node| node.text_id == 6)
            .unwrap();
        call.name = Some("invoke.6".to_string());
        let mut inliner = BlockInvokeInliner::new(&package).unwrap();
        assert!(matches!(
            inliner.inline_block("untouched").unwrap(),
            Cow::Borrowed(_)
        ));
        // Each copy of first adds one node, and each copy of second adds two.
        let copies = [("first".to_owned(), 2), ("second".to_owned(), 3)];
        assert_eq!(
            inline_block_calls_with_unrolling(package.clone(), &copies, 7).unwrap_err(),
            "expanding calls in block 'second' exceeds the budget of 1 additional IR nodes",
        );
        inline_block_calls_with_unrolling(package.clone(), &copies, 8).unwrap();
        let expanded = inline_block_invokes_in_package(package).unwrap();
        let first = expanded.get_block("first").unwrap();
        let labels: Vec<_> = first
            .nodes
            .iter()
            .filter_map(|node| match &node.payload {
                NodePayload::Cover { label, .. } => Some(label.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(labels, ["invoke_6_was_seen__1"]);
        let second = expanded.get_block("second").unwrap();
        assert!(
            !second
                .nodes
                .iter()
                .any(|node| matches!(node.payload, NodePayload::Invoke { .. }))
        );

        let text = expanded.to_string();
        let reparsed = Parser::new(&text).parse_and_validate_package().unwrap();
        assert_eq!(
            inline_block_invokes_in_package(reparsed)
                .unwrap()
                .to_string(),
            text
        );
    }

    #[test]
    fn pin_feedback_is_accepted_before_and_after_inlining() {
        let ir = r#"package pins
fn drive(sensed: bits[1] id=1) -> bits[1] {
  ret zero: bits[1] = literal(value=0, id=2)
}
block child(data: bits[1], io: bits[1]) {
  ext_inout_net pad(bits[1])
  io: () = ext_inout_port(name=io, net=pad, id=10)
  data: bits[1] = input_port(name=data, id=3)
  on: bits[1] = literal(value=1, id=4)
  driven: bits[1] = invoke(data, to_apply=drive, id=5)
  drive_pad: () = ext_inout_drive(driven, on, net=pad, id=6)
}
top block parent(pin: bits[1]) {
  ext_inout_net bus(bits[1])
  instantiation cell(block=child, kind=block)
  pin: () = ext_inout_port(name=pin, net=bus, id=11)
  bind_pin: () = ext_instantiation_inout(instantiation=cell, port_name=io, net=bus, id=7)
  sample: bits[1] = ext_inout_read(net=bus, id=8)
  sense: () = instantiation_input(sample, instantiation=cell, port_name=data, id=9)
}
"#;
        for body in ["literal(value=0, id=2)", "identity(sensed, id=2)"] {
            let source = ir.replace("literal(value=0, id=2)", body);
            let package = Parser::new(&source).parse_and_verify_package().unwrap();
            inline_block_invokes_in_package(package).unwrap();
        }
    }

    #[test]
    fn nested_foreign_function_is_rejected_without_committing_ids() {
        let ir = r#"package foreign_calls

#[ // a foreign cell with a behavioral body
  ffi_proto("""code_template: "custom_cell {fn} (.x({x}), .out({return}));"
""")]
fn foreign(x: bits[1] id=1) -> bits[1] {
  ret x: bits[1] = param(name=x, id=1)
}

fn nested(x: bits[1] id=2) -> bits[1] {
  ret delegated: bits[1] = invoke(x, to_apply=foreign, id=3)
}

block caller(x: bits[1], out: bits[1]) {
  x: bits[1] = input_port(name=x, id=4)
  called: bits[1] = invoke(x, to_apply=nested, id=5)
  out: () = output_port(called, name=out, id=6)
}
"#;
        let package = Parser::new(ir).parse_and_validate_package().unwrap();
        let mut inliner = BlockInvokeInliner::new(&package).unwrap();
        assert_eq!(
            inliner.inline_block("caller").unwrap_err(),
            "block 'caller' invokes foreign function 'foreign'; use an extern instantiation to preserve its implementation"
        );
        assert_eq!(inliner.last_id, package_max_emitted_node_id(&package));
    }
}
