// SPDX-License-Identifier: Apache-2.0

//! Discover independent clock-edge calls while block invokes are still
//! explicit.

use std::collections::{BTreeMap, HashSet};

use xlsynth_pir::ir::{
    Block, Fn, Node, NodePayload as P, NodeRef, Package, PackageMember, RegisterAccesses, Type,
    Unop,
};
use xlsynth_pir::ir_utils::{Users, compute_users};

/// Calls to one pure function whose results are only needed at the clock edge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvokeBatch {
    pub callee: String,
    pub calls: Vec<BatchCall>,
}

/// One invocation and the register that receives its result at the edge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchCall {
    pub invoke: NodeRef,
    pub register: String,
    pub guard: Option<BatchGuard>,
}

/// When the selector is inactive the caller writes zero to the register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchGuard {
    pub selector: NodeRef,
    pub active_high: bool,
}

/// Accept only pure bit-vector leaves. Inspect every node, including effects
/// outside the return cone. Nested calls require a separate purity analysis.
fn pure_bits(f: &Fn) -> bool {
    f.ffi_proto().is_none() && f.ret_node_ref.is_some() && f.nodes.iter().all(bit_node)
}

/// Bit-vector operations that are total and have no observable effects.
pub(super) fn bit_node(n: &Node) -> bool {
    matches!(n.payload, P::Nil)
        || (matches!(n.ty, Type::Bits(1..))
            && matches!(
                n.payload,
                P::Param
                    | P::Literal(_)
                    | P::Unop(..)
                    | P::Binop(..)
                    | P::Nary(..)
                    | P::SignExt { .. }
                    | P::ZeroExt { .. }
                    | P::DynamicBitSlice { .. }
                    | P::BitSlice { .. }
                    | P::BitSliceUpdate { .. }
                    | P::Sel { .. }
                    | P::PrioritySel { .. }
                    | P::OneHotSel { .. }
                    | P::OneHot { .. }
                    | P::Encode { .. }
                    | P::Decode { .. }
            ))
}

/// Follow only a single-consumer path. Any other consumer could need the
/// result this cycle, including an argument or guard of another batch.
fn edge_use(
    block: &Block,
    users: &Users,
    regs: &RegisterAccesses<'_>,
    invoke: NodeRef,
) -> Option<BatchCall> {
    let mut value = invoke;
    let mut guard = None;
    loop {
        let &[user] = users.get(&value)? else {
            return None;
        };
        match &block.get_node(user).payload {
            P::Unop(Unop::Identity, _) => value = user,
            P::Sel {
                selector,
                cases,
                default: None,
            } if guard.is_none() => {
                let &[lo, hi] = cases.as_slice() else {
                    return None;
                };
                // User lists deduplicate nodes. Check the selector explicitly
                // because a one-bit call could be both selector and data.
                if *selector == value || block.get_node(*selector).ty != Type::Bits(1) {
                    return None;
                }
                let other = if hi == value {
                    lo
                } else if lo == value {
                    hi
                } else {
                    return None;
                };
                if !matches!(&block.get_node(other).payload,P::Literal(v) if v.bits_equals_u64_value(0))
                {
                    return None;
                }
                guard = Some(BatchGuard {
                    selector: *selector,
                    active_high: hi == value,
                });
                value = user;
            }
            P::RegisterWrite {
                arg,
                register,
                load_enable: None,
                reset: None,
            } if *arg == value
                && regs.unique_write(register).ok()? == user
                && users.get(&user)?.is_empty() =>
            {
                return Some(BatchCall {
                    invoke,
                    register: register.clone(),
                    guard,
                });
            }
            _ => return None,
        }
    }
}

/// Group deferrable invokes in a verified block before function inlining.
///
/// No selected result has a path to another call's inputs or selector. Old
/// register reads are independent of this edge's writes, including feedback.
/// Capture input values and guards before committing any writes. A backend can
/// decline groups based on types, cost or supported operations. Node references
/// in the plan are valid only for this unchanged block graph.
pub fn plan_invoke_batches(package: &Package, block: &Block) -> Vec<InvokeBatch> {
    let pure: HashSet<_> = package
        .members
        .iter()
        .filter_map(|member| match member {
            PackageMember::Function(f) if pure_bits(f) => Some(f.name.as_str()),
            _ => None,
        })
        .collect();
    let users = compute_users(block);
    let regs = block.register_accesses();
    let mut batches: BTreeMap<&str, Vec<BatchCall>> = BTreeMap::new();
    for (index, node) in block.nodes.iter().enumerate() {
        let P::Invoke { to_apply, .. } = &node.payload else {
            continue;
        };
        if pure.contains(to_apply.as_str())
            && let Some(call) = edge_use(block, &users, &regs, NodeRef { index })
        {
            batches.entry(to_apply).or_default().push(call);
        }
    }
    batches
        .into_iter()
        .filter(|(_, calls)| calls.len() > 1)
        .map(|(callee, calls)| InvokeBatch {
            callee: callee.to_owned(),
            calls,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_pir::ir_parser::Parser;

    const PAIR: &str = r#"package example

fn flip(x: bits[1] id=1) -> bits[1] {
  ret n: bits[1] = not(x, id=2)
}

top block pair(clk: clock, gate: bits[1], out: bits[1]) {
  reg a(bits[1])
  reg b(bits[1])
  gate: bits[1] = input_port(name=gate, id=3)
  old_a: bits[1] = register_read(register=a, id=4)
  old_b: bits[1] = register_read(register=b, id=5)
  fa: bits[1] = invoke(old_b, to_apply=flip, id=6)
  fb: bits[1] = invoke(old_a, to_apply=flip, id=7)
  z: bits[1] = literal(value=0, id=8)
  ga: bits[1] = sel(gate, cases=[fa, z], id=9)
  gb: bits[1] = sel(gate, cases=[z, fb], id=10)
  copy: bits[1] = identity(ga, id=11)
  wa: () = register_write(copy, register=a, id=12)
  wb: () = register_write(gb, register=b, id=13)
  out: () = output_port(old_a, name=out, id=14)
}"#;

    fn plan(source: &str) -> Vec<InvokeBatch> {
        let pkg = Parser::new(source).parse_and_validate_package().unwrap();
        plan_invoke_batches(&pkg, pkg.get_top_block().unwrap())
    }

    #[test]
    fn batches_cross_feedback_through_old_register_values() {
        let groups = plan(PAIR);
        let [group] = groups.as_slice() else {
            panic!("missing group")
        };
        assert_eq!(group.callee, "flip");
        let [a, b] = group.calls.as_slice() else {
            panic!("missing calls")
        };
        assert_eq!(a.register, "a");
        assert_eq!(b.register, "b");
        let ga = a.guard.unwrap();
        let gb = b.guard.unwrap();
        assert_eq!(ga.selector, gb.selector);
        assert!(!ga.active_high);
        assert!(gb.active_high);
    }

    #[test]
    fn accepts_direct_writes_without_guard() {
        let source = PAIR
            .replace("sel(gate, cases=[fa, z],", "identity(fa,")
            .replace("sel(gate, cases=[z, fb],", "identity(fb,");
        let groups = plan(&source);
        assert_eq!(groups[0].calls.len(), 2);
        assert!(groups[0].calls.iter().all(|call| call.guard.is_none()));
    }

    #[test]
    fn rejects_calls_with_current_tick_users() {
        for (from, to) in [
            ("invoke(old_a", "invoke(fa"),
            ("sel(gate, cases=[z, fb]", "sel(fa, cases=[z, fb]"),
            ("sel(gate, cases=[fa, z]", "sel(fa, cases=[fa, z]"),
            ("output_port(old_a", "output_port(ga"),
        ] {
            assert!(plan(&PAIR.replace(from, to)).is_empty(), "{to}");
        }
    }

    #[test]
    fn rejects_nonzero_fallback_and_conditional_writes() {
        for (from, to) in [
            ("literal(value=0", "literal(value=1"),
            ("register=b, id=13", "register=b, load_enable=gate, id=13"),
        ] {
            assert!(plan(&PAIR.replace(from, to)).is_empty(), "{to}");
        }
    }

    #[test]
    fn rejects_foreign_functions_even_with_a_pure_body() {
        let source = PAIR.replace(
            "fn flip",
            r#"#[ffi_proto("""code_template: "custom_cell {fn} (.x({x}), .out({return}));"
""")]
fn flip"#,
        );
        assert!(plan(&source).is_empty());
    }

    #[test]
    fn inlining_erases_the_calls_that_discovery_groups() {
        let pkg = Parser::new(PAIR).parse_and_validate_package().unwrap();
        assert_eq!(
            plan_invoke_batches(&pkg, pkg.get_top_block().unwrap()).len(),
            1
        );
        let inline =
            xlsynth_pir::block_invoke_inline::inline_block_invokes_in_package(pkg).unwrap();
        assert!(plan_invoke_batches(&inline, inline.get_top_block().unwrap()).is_empty());
    }

    #[test]
    fn rejects_effect_outside_the_return_cone() {
        let source = PAIR.replace(
            "  ret n",
            "  c: () = cover(x, label=\"hit\", id=20)\n  ret n",
        );
        assert!(plan(&source).is_empty());
    }
}
