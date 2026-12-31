// SPDX-License-Identifier: Apache-2.0

//! Tuple-field dependencies across calls in a verified IR package.

use std::collections::{BTreeSet, HashMap, HashSet};

use super::{BuilderError, DependencyGraph, invalid};
use crate::ir::{self, NodePayload, NodeRef, Unop};
use crate::ir_utils::{operands, sccs_from_dependencies};

/// Check helper feedback after instance ports have become ordinary operands.
/// Projecting directly through the connected graph keeps tuple fields distinct
/// even when an entire tuple crosses a port. Calls outside the original cyclic
/// components cannot participate, including any retained block calls.
pub(crate) fn has_call_cycle<'p>(
    graph: &ir::NodeGraph,
    cyclic_calls: &BTreeSet<usize>,
    get_fn: &dyn Fn(&str) -> Option<&'p ir::Fn>,
) -> Result<bool, BuilderError> {
    let mut functions = FunctionDependencies::new(get_fn);
    let mut deps = DependencyGraph::new(graph.nodes.len());
    while deps.dependencies.len() < deps.len() {
        let (index, fields) = deps.value(deps.dependencies.len());
        let payload = &graph.nodes[index].payload;
        if matches!(payload, NodePayload::Invoke { .. }) && !cyclic_calls.contains(&index) {
            deps.dependencies.push(Vec::new());
            continue;
        }
        let edges = functions
            .dependencies(index, fields, payload)?
            .into_iter()
            .map(|value| deps.intern(value))
            .collect::<Result<_, _>>()?;
        deps.dependencies.push(edges);
    }
    Ok(sccs_from_dependencies(&deps.dependencies)
        .iter()
        .any(|scc| scc.cyclic))
}

/// A node or formal parameter and the tuple indices selected from it.
/// An empty path selects the entire value.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Projection {
    /// A graph node index for an operand, or a zero-based parameter ordinal
    /// for a result of [`FunctionDependencies::parameters`].
    pub index: usize,
    /// Tuple indices from innermost to outermost. For `x.0.1` this is `[1, 0]`.
    pub fields: Vec<usize>,
}

impl Projection {
    /// Select the entire node value.
    pub fn whole(node: NodeRef) -> Self {
        Self {
            index: node.index,
            fields: Vec::new(),
        }
    }

    /// Select a tuple field using the same order as [`Self::fields`].
    pub fn at(node: NodeRef, fields: &[usize]) -> Self {
        Self {
            index: node.index,
            fields: fields.to_vec(),
        }
    }
}

/// Memoizes the formal parameters and fields used by each demanded return
/// projection. The caller substitutes its own operands at each invoke site.
pub struct FunctionDependencies<'a, 'p> {
    pub(super) get_fn: &'a dyn Fn(&str) -> Option<&'p ir::Fn>,
    functions: HashMap<&'p str, FunctionSummary>,
}

/// Maps each demanded return field path to the formal parameter fields it uses.
#[derive(Default)]
struct FunctionSummary {
    returns: HashMap<Vec<usize>, Vec<Projection>>,
    param_ordinals: Option<HashMap<NodeRef, usize>>,
}

/// A call whose selected return cone is awaiting traversal or a callee summary.
struct ReturnCone<'p> {
    function: &'p ir::Fn,
    fields: Vec<usize>,
    pending: Vec<Projection>,
    visited: HashSet<Projection>,
    params: BTreeSet<Projection>,
}

impl<'p> ReturnCone<'p> {
    fn new(function: &'p ir::Fn, fields: &[usize]) -> Result<Self, BuilderError> {
        let result = function
            .ret_node_ref
            .ok_or_else(|| invalid(format!("function '{}' has no return value", function.name)))?;
        Ok(Self {
            function,
            fields: fields.to_vec(),
            pending: vec![Projection::at(result, fields)],
            visited: HashSet::new(),
            params: BTreeSet::new(),
        })
    }
}

/// A node's dependencies can be substituted once its callee summary is cached.
enum DependencyStep<'p> {
    Operands(Vec<Projection>),
    NeedsSummary(&'p ir::Fn),
}

impl<'a, 'p> FunctionDependencies<'a, 'p> {
    /// Resolve calls against one verified package. Function names must
    /// identify the same definitions for the lifetime of the cache.
    pub fn new(get_fn: &'a dyn Fn(&str) -> Option<&'p ir::Fn>) -> Self {
        Self {
            get_fn,
            functions: HashMap::new(),
        }
    }

    /// Which parameters and fields does the selected result depend on?
    /// Supply a concrete function from the same package as the lookup.
    /// The returned indices are parameter ordinals in signature order.
    pub fn parameters(
        &mut self,
        function: &'p ir::Fn,
        fields: &[usize],
    ) -> Result<&[Projection], BuilderError> {
        let name = function.name.as_str();
        if function.ffi_proto().is_some() {
            return Err(invalid(format!("cannot project foreign function '{name}'")));
        }
        if !self
            .functions
            .get(name)
            .is_some_and(|summary| summary.returns.contains_key(fields))
        {
            self.summarize_return(function, fields)?;
        }
        // Sort outermost field first so a tuple precedes all its
        // descendants. Bind it once and read those fields locally.
        let params = self
            .functions
            .get_mut(name)
            .unwrap()
            .returns
            .get_mut(fields)
            .unwrap();
        params.sort_unstable_by(|a, b| {
            a.index
                .cmp(&b.index)
                .then_with(|| a.fields.iter().rev().cmp(b.fields.iter().rev()))
        });
        params.dedup_by(|field, tuple| {
            field.index == tuple.index && field.fields.ends_with(&tuple.fields)
        });
        Ok(params)
    }

    /// Return the operand projections needed for one node or tuple field.
    /// Supply the node's index and payload from the same graph. Result
    /// indices refer to nodes of that graph, including for function calls.
    /// Foreign functions conservatively depend on all arguments.
    pub fn dependencies(
        &mut self,
        index: usize,
        fields: &[usize],
        payload: &NodePayload,
    ) -> Result<Vec<Projection>, BuilderError> {
        loop {
            match self.dependency_step(index, fields, payload)? {
                DependencyStep::Operands(edges) => return Ok(edges),
                DependencyStep::NeedsSummary(function) => {
                    self.summarize_return(function, fields)?
                }
            }
        }
    }

    /// Resolves a single node using the summaries already available.
    fn dependency_step(
        &self,
        index: usize,
        fields: &[usize],
        payload: &NodePayload,
    ) -> Result<DependencyStep<'p>, BuilderError> {
        let edges = match payload {
            NodePayload::TupleIndex { tuple, index } => {
                let mut input = Projection::at(*tuple, fields);
                input.fields.push(*index);
                vec![input]
            }
            NodePayload::Tuple(members) if !fields.is_empty() => {
                let (&index, rest) = fields.split_last().unwrap();
                let member = members
                    .get(index)
                    .ok_or_else(|| invalid("tuple projection out of bounds"))?;
                vec![Projection::at(*member, rest)]
            }
            NodePayload::Unop(Unop::Identity, input) => vec![Projection::at(*input, fields)],
            NodePayload::Sel { selector, .. }
            | NodePayload::PrioritySel { selector, .. }
            | NodePayload::OneHotSel { selector, .. }
                if !fields.is_empty() =>
            {
                // The control is scalar. Each data alternative contributes
                // only the requested field.
                operands(payload)
                    .into_iter()
                    .map(|arg| {
                        if arg == *selector {
                            Projection::whole(arg)
                        } else {
                            Projection::at(arg, fields)
                        }
                    })
                    .collect()
            }
            NodePayload::Invoke { to_apply, operands } => {
                if let Some(params) = self
                    .functions
                    .get(to_apply.as_str())
                    .and_then(|summary| summary.returns.get(fields))
                {
                    params
                        .iter()
                        .map(|param| {
                            let arg = operands
                                .get(param.index)
                                .ok_or_else(|| invalid("missing invoke operand"))?;
                            Ok(Projection::at(*arg, &param.fields))
                        })
                        .collect::<Result<_, BuilderError>>()?
                } else {
                    let function = (self.get_fn)(to_apply)
                        .ok_or_else(|| invalid(format!("missing invoked function '{to_apply}'")))?;
                    if function.ffi_proto().is_none() {
                        return Ok(DependencyStep::NeedsSummary(function));
                    }
                    // The external implementation can use any argument.
                    operands.iter().copied().map(Projection::whole).collect()
                }
            }
            _ if fields.is_empty() => operands(payload)
                .into_iter()
                .map(Projection::whole)
                .collect(),
            // Treat a field of an opaque producer as depending on the entire
            // value, including its implicit instance connections in a block.
            _ => vec![Projection {
                index,
                fields: Vec::new(),
            }],
        };
        Ok(DependencyStep::Operands(edges))
    }

    /// Walks selected return cones on a heap stack, stopping at formal
    /// parameters.
    fn summarize_return(
        &mut self,
        function: &'p ir::Fn,
        fields: &[usize],
    ) -> Result<(), BuilderError> {
        let mut stack = vec![ReturnCone::new(function, fields)?];
        let mut active = HashSet::from([function.name.as_str()]);
        while let Some(frame) = stack.last_mut() {
            let Some(value) = frame.pending.pop() else {
                let finished = stack.pop().unwrap();
                let name = finished.function.name.as_str();
                active.remove(name);
                self.functions
                    .entry(name)
                    .or_default()
                    .returns
                    .insert(finished.fields, finished.params.into_iter().collect());
                continue;
            };
            if frame.visited.contains(&value) {
                continue;
            }
            let function = frame.function;
            let node = NodeRef { index: value.index };
            let payload = &function.get_node(node).payload;
            if matches!(payload, NodePayload::Param) {
                let summary = self.functions.entry(&function.name).or_default();
                let indices = summary
                    .param_ordinals
                    .get_or_insert_with(|| function.params.iter().copied().zip(0..).collect());
                let &index = indices
                    .get(&node)
                    .ok_or_else(|| invalid("unlisted function parameter"))?;
                frame.params.insert(Projection {
                    index,
                    fields: value.fields.clone(),
                });
            } else {
                match self.dependency_step(value.index, &value.fields, payload)? {
                    DependencyStep::Operands(edges) => frame.pending.extend(edges),
                    DependencyStep::NeedsSummary(callee) => {
                        if !active.insert(callee.name.as_str()) {
                            return Err(invalid(format!("recursive invoke of '{}'", callee.name)));
                        }
                        let child = ReturnCone::new(callee, &value.fields)?;
                        // Replay this invoke after its summary has been cached.
                        frame.pending.push(value);
                        stack.push(child);
                        continue;
                    }
                }
            }
            frame.visited.insert(value);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::fmt::Write;

    use super::{FunctionDependencies, Projection};
    use crate::ir_parser::Parser;

    #[test]
    fn foreign_body_cannot_narrow_cached_dependencies() {
        let source = r#"package foreign
#[ffi_proto("code_template: 'assign {return} = {x} ^ {y};'")]
fn external(x: bits[1] id=1, y: bits[1] id=2) -> bits[1] {
  ret first: bits[1] = identity(x, id=3)
}
top fn caller(a: bits[1] id=4, b: bits[1] id=5) -> bits[1] {
  ret result: bits[1] = invoke(a, b, to_apply=external, id=6)
}
"#;
        let package = Parser::new(source).parse_and_verify_package().unwrap();
        let get_fn = |name: &str| package.get_fn(name);
        let mut analysis = FunctionDependencies::new(&get_fn);
        let external = package.get_fn("external").unwrap();
        assert!(analysis.parameters(external, &[]).is_err());

        let caller = package.get_top_fn().unwrap();
        let result = caller.ret_node_ref.unwrap();
        assert_eq!(
            analysis
                .dependencies(result.index, &[], &caller.get_node(result).payload)
                .unwrap(),
            [
                Projection::whole(caller.params[0]),
                Projection::whole(caller.params[1])
            ]
        );
    }

    #[test]
    fn deep_call_chain_preserves_selected_argument() {
        let mut source = String::from(
            r#"package deep_calls

fn helper0(x: bits[1] id=1, y: bits[1] id=2) -> (bits[1], bits[1]) {
  ret pair: (bits[1], bits[1]) = tuple(x, y, id=3)
}
"#,
        );
        // Each wrapper swaps its arguments. After an even number of swaps
        // the first result field comes from the outermost first parameter.
        const DEPTH: usize = 2048;
        for layer in 1..=DEPTH {
            writeln!(
                source,
                r#"
fn helper{layer}(x: bits[1] id={x}, y: bits[1] id={y}) -> (bits[1], bits[1]) {{
  ret result: (bits[1], bits[1]) = invoke(y, x, to_apply=helper{prev}, id={result})
}}"#,
                x = 3 * layer + 1,
                y = 3 * layer + 2,
                result = 3 * layer + 3,
                prev = layer - 1
            )
            .unwrap();
        }
        let package = Parser::new(&source).parse_and_verify_package().unwrap();
        let wrapper = package.get_fn(&format!("helper{DEPTH}")).unwrap();
        let result = wrapper.ret_node_ref.unwrap();
        let get_fn = |name: &str| package.get_fn(name);
        let mut analysis = FunctionDependencies::new(&get_fn);
        assert_eq!(
            analysis
                .dependencies(result.index, &[0], &wrapper.get_node(result).payload)
                .unwrap(),
            [Projection::whole(wrapper.params[0])]
        );
    }
}
