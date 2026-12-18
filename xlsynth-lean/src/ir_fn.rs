// SPDX-License-Identifier: Apache-2.0

//! Export a pure XLS call graph as Lean definitions shared by evaluators and
//! proofs.
//!
//! Each function has local lets for its computations and refers to callees by
//! name.

use std::borrow::Cow;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use xlsynth_pir::IrValue;
use xlsynth_pir::desugar_extensions::desugar_extensions_in_fn;
use xlsynth_pir::ir::{
    Binop, Fn as IrFn, FunctionType, NaryOp, Node, NodePayload as P, NodeRef, Package, Type, Unop,
};
use xlsynth_pir::ir_inline::reachable_functions_in_dependency_order;
use xlsynth_pir::ir_utils::compact_and_toposort;
use xlsynth_pir::ir_verify::verify_functions;

use crate::local_expr::{
    LeanOperand, LocalRenderer, RenderError, bit_width, write_body_elaboration_limits,
};
use crate::support::write_file;
use crate::{LeanError, LeanModuleName};

mod arrays;
mod partition;

const MODULE_HEADER: &str = "-- SPDX-License-Identifier: Apache-2.0\nimport XlsynthLean.IR\n\n";

/// An executable word-level Lean module and the XLS signature of its public
/// `eval`.
#[derive(Debug)]
pub struct LeanFunction {
    module_name: LeanModuleName,
    signature: FunctionType,
    source: String,
}

impl LeanFunction {
    pub fn lean_source(&self) -> &str {
        &self.source
    }

    /// Declarations that can be nested in a batch driver after its imports.
    pub(crate) fn declarations(&self) -> &str {
        &self.source[MODULE_HEADER.len()..]
    }

    pub fn module_name(&self) -> &LeanModuleName {
        &self.module_name
    }

    pub fn signature(&self) -> &FunctionType {
        &self.signature
    }

    /// Writes the generated module under `root`. The Lean project supplies
    /// its `XlsynthLean.IR` import.
    pub fn write_to(&self, root: &Path) -> Result<PathBuf, LeanError> {
        let path = self.module_name.source_path();
        write_file(root, &path, self.source.as_bytes())?;
        Ok(root.join(path))
    }
}

/// Converts a selected pure function and its reachable callees to executable
/// Lean definitions.
///
/// Supply `top` to select a function by name. With `None`, the package must
/// have a function top or, if it has no top, a single function. The generated
/// `eval` names that function and preserves its positional argument and result
/// types.
///
/// Export fails on invalid IR or unsupported operations and types in the
/// selected call graph, including zero-length arrays.
pub fn export_ir_function(
    package: &Package,
    top: Option<&str>,
    module_name: &LeanModuleName,
) -> Result<LeanFunction, LeanError> {
    let entry = match top {
        Some(name) => package.get_named_or_top_or_sole_fn(name),
        None => package.get_top_or_sole_fn(),
    }
    .map_err(LeanError::InvalidIr)?;
    let functions = prepare_function_defs(package, &[&entry.name])?;
    let ns = module_name.lean_identifier();
    let mut source =
        format!("{MODULE_HEADER}namespace {ns}\nset_option linter.unusedVariables false\n\n");
    // A long chain is now several declarations. Parameter binders and
    // Packed instances can still be large even for a short calculation.
    write_body_elaboration_limits(
        &mut source,
        functions.iter().map(|f| {
            let params = f.param_nodes().count() + 1;
            let size = if f.nodes.len().saturating_sub(params) <= partition::MAX_LEAF_OPERATIONS {
                f.nodes.len()
            } else {
                params.max(partition::MAX_LEAF_OPERATIONS)
            };
            (&f.graph, size)
        }),
    );
    for f in &functions {
        emit_function(&mut source, f, &|name| Ok(function_name(name)))?;
    }
    let signature = entry.get_type();
    let mut input_width = 0usize;
    let mut call = "eval".to_owned();
    for ty in &signature.param_types {
        write!(
            call,
            " (_root_.XlsynthLean.IR.Packed.unpack (inputs.toNat >>> {input_width}))"
        )
        .unwrap();
        input_width = input_width
            .checked_add(width(ty)?)
            .ok_or_else(|| LeanError::InvalidIr("combined input width overflow".into()))?;
    }
    let result_width = width(&signature.return_type)?;
    writeln!(source, "abbrev eval := {}\n", function_name(&entry.name)).unwrap();
    writeln!(source, "def evalPacked (inputs : BitVec {input_width}) : BitVec {result_width} :=\n  BitVec.ofNat _ (_root_.XlsynthLean.IR.Packed.pack ({call}))\n\nend {ns}").unwrap();
    Ok(LeanFunction {
        module_name: module_name.clone(),
        signature,
        source,
    })
}

/// Checks and normalizes reachable helpers in Lean declaration order. The
/// enclosing exporter can inspect their signatures and size its module first.
pub(crate) fn prepare_function_defs<'pkg>(
    package: &'pkg Package,
    roots: &[&str],
) -> Result<Vec<Cow<'pkg, IrFn>>, LeanError> {
    let functions =
        reachable_functions_in_dependency_order(package, roots).map_err(LeanError::InvalidIr)?;
    let mut prepared = Vec::with_capacity(functions.len());
    for f in functions {
        for node in &f.nodes {
            check_supported(f, node)?;
        }
        prepared.push(compact_and_toposort(f).map_err(LeanError::InvalidIr)?);
    }
    let reachable: Vec<_> = prepared.iter().map(Cow::as_ref).collect();
    verify_functions(&reachable).map_err(|e| LeanError::InvalidIr(e.to_string()))?;
    for f in &mut prepared {
        if f.nodes.iter().any(|n| n.payload.is_extension_op()) {
            desugar_extensions_in_fn(f.to_mut())
                .map_err(|e| LeanError::InvalidIr(e.to_string()))?;
        }
    }
    Ok(prepared)
}

/// Applies a Lean function to operands, grouping compound expressions.
pub(crate) fn invoke_expr(
    callee: String,
    operands: impl IntoIterator<Item = LeanOperand>,
) -> String {
    std::iter::once(callee)
        .chain(operands.into_iter().map(LeanOperand::into_argument))
        .collect::<Vec<_>>()
        .join(" ")
}

fn width(ty: &Type) -> Result<usize, LeanError> {
    bit_width(ty).map_err(LeanError::InvalidIr)
}

/// Uses an injective ASCII spelling even for names that contain Lean syntax.
fn function_name(name: &str) -> String {
    let mut result = "ir_".to_owned();
    for b in name.bytes() {
        if b.is_ascii_alphanumeric() {
            result.push(char::from(b));
        } else {
            write!(result, "_{b:02x}").unwrap();
        }
    }
    result
}

fn unsupported_type_reason(ty: &Type) -> Option<&'static str> {
    match ty {
        Type::Token => Some("token-valued type"),
        Type::Bits(_) => None,
        Type::Tuple(fields) => fields
            .iter()
            .find_map(|field| unsupported_type_reason(field)),
        Type::Array(a) if a.element_count == 0 => Some("zero-length array"),
        Type::Array(a) => unsupported_type_reason(&a.element_type),
    }
}

/// Check even unused nodes so an unsupported observation cannot silently
/// disappear.
fn check_supported(f: &IrFn, node: &Node) -> Result<(), LeanError> {
    let reason = match &node.payload {
        P::Binop(Binop::Smulp | Binop::Umulp, ..) => "partial-product multiply",
        P::CountedFor { .. } => "loop",
        P::AfterAll(_) | P::Assert { .. } | P::Trace { .. } | P::Cover { .. } => "token or event",
        P::InputPort { .. }
        | P::OutputPort { .. }
        | P::InstantiationInput { .. }
        | P::InstantiationOutput { .. }
        | P::RegisterRead { .. }
        | P::RegisterWrite { .. } => "block operation",
        _ => match unsupported_type_reason(&node.ty) {
            Some(reason) => reason,
            None => return Ok(()),
        },
    };
    Err(LeanError::UnsupportedIr {
        function: f.name.clone(),
        op: node.payload.get_operator().to_owned(),
        id: node.text_id,
        reason,
    })
}

/// Emit a verified function in dependency order. Each invoke has its own
/// binding, even when two applications share the same callee and operands.
pub(crate) fn emit_function(
    out: &mut String,
    f: &IrFn,
    callee_name: &dyn Fn(&str) -> Result<String, LeanError>,
) -> Result<(), LeanError> {
    let renderer = LocalRenderer::Function;
    let function = callee_name(&f.name)?;
    let signature = f
        .param_nodes()
        .map(|p| format!(" (n{} : {})", p.text_id, renderer.lean_type(&p.ty)))
        .collect::<String>();
    let result_type = renderer.lean_type(&f.ret_ty);
    let header = format!("def {function}{signature} : {result_type} :=\n");
    let (scheduled, operations) = arrays::schedule(f)?;
    partition::emit(out, scheduled, callee_name, &function, &header, &operations)
}

fn emit_binding(
    out: &mut String,
    f: &IrFn,
    reference: NodeRef,
    callee_name: &dyn Fn(&str) -> Result<String, LeanError>,
    variable: &dyn Fn(NodeRef) -> String,
    table: Option<String>,
) -> Result<(), LeanError> {
    let name = |r| LeanOperand::Atom(variable(r));
    let n = f.get_node(reference);
    let e = match &n.payload {
        P::Map { array, to_apply } => {
            format!(
                "Vector.map {} {}",
                callee_name(to_apply)?,
                name(*array).into_argument()
            )
        }
        P::Invoke { to_apply, operands } => {
            invoke_expr(callee_name(to_apply)?, operands.iter().copied().map(name))
        }
        _ => local_rhs(f, reference, table, name)?,
    };
    let_prefix(out, n, &variable(reference));
    out.push_str(&e);
    Ok(())
}

/// Start a binding for either a complete value or a scalar with a pending
/// numeral.
fn let_prefix(out: &mut String, n: &Node, name: &str) {
    write!(out, "let {name}").unwrap();
    // BitVec.ofNat already gives a scalar literal its checked width.
    if !word_operation(&n.payload) && !matches!(&n.payload, P::Literal(IrValue::Bits(_))) {
        write!(out, " : {}", LocalRenderer::Function.lean_type(&n.ty)).unwrap();
    }
    out.push_str(" := ");
}

fn local_rhs(
    f: &IrFn,
    reference: NodeRef,
    table: Option<String>,
    operand: impl Fn(NodeRef) -> LeanOperand,
) -> Result<String, LeanError> {
    let n = f.get_node(reference);
    LocalRenderer::Function
        .local_rhs(f, reference, table, |r| {
            Ok::<_, std::convert::Infallible>(operand(r))
        })
        .map_err(|error| match error {
            RenderError::Unsupported => LeanError::UnsupportedIr {
                function: f.name.clone(),
                op: n.payload.get_operator().to_owned(),
                id: n.text_id,
                reason: "no word-level translation",
            },
            RenderError::Invalid(reason) => LeanError::InvalidIr(reason),
            RenderError::Operand(never) => match never {},
        })
}

/// PIR checks that the operands determine the result width. Each operand
/// occurs once in the rendered expression, so it can itself be an expression.
fn word_operation(payload: &P) -> bool {
    matches!(
        payload,
        P::Binop(Binop::Add | Binop::Sub, _, _)
            | P::Unop(Unop::Neg | Unop::Not | Unop::Reverse, _)
            | P::Nary(
                NaryOp::And | NaryOp::Or | NaryOp::Xor | NaryOp::Nand | NaryOp::Nor,
                _
            )
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::local_expr::write_elaboration_limits;
    use xlsynth_pir::ir_parser::Parser;
    use xlsynth_pir::ir_utils::direct_function_references;

    const FOLD_INPUTS: &str = "top fn f(w0: bits[8] id=1, a0: bits[8] id=2) -> bits[8] {";

    // Save a batch of running words before folding them into the accumulator.
    fn fold_source(inputs: &str, batch: usize, word_first: bool) -> String {
        let mut ir = format!("package fold\n{inputs}\n");
        let mut steps = String::new();
        for i in 1..=192 {
            let prev = i - 1;
            let id = 2 * i + 1;
            writeln!(ir, "w{i}: bits[8] = add(w{prev}, a0, id={id})").unwrap();
            let args = if word_first {
                format!("w{i}, a{prev}")
            } else {
                format!("a{prev}, w{i}")
            };
            let ret = if i == 192 { "ret " } else { "" };
            writeln!(steps, "{ret}a{i}: bits[8] = xor({args}, id={})", id + 1).unwrap();
            if i % batch == 0 || i == 192 {
                ir.push_str(&steps);
                steps.clear();
            }
        }
        ir.push('}');
        let pkg = Parser::new(&ir).parse_and_validate_package().unwrap();
        let name = LeanModuleName::new("Fold").unwrap();
        export_ir_function(&pkg, None, &name)
            .unwrap()
            .lean_source()
            .to_owned()
    }

    #[test]
    fn keep_fold_products_small_in_either_operand_order() {
        let delayed = fold_source(FOLD_INPUTS, 192, false);
        let immediate = fold_source(FOLD_INPUTS, 1, true);
        for source in [delayed, immediate] {
            assert!(source.contains("def xls_segment_"));
            // The key, running word and accumulator fit in two pairs.
            assert!(source.matches("def xls_pair_").count() <= 2);
        }
    }

    #[test]
    fn keep_batched_fold_when_result_order_would_delay_more_words() {
        // Both orders exceed one group's width. Following the last word
        // first would build all 192 before the first XOR, instead of 65.
        let source = fold_source(FOLD_INPUTS, 65, true);
        let (_, second) = source.split_once("def xls_segment_1_2 :").unwrap();
        assert!(second.split("\n\n").next().unwrap().contains("BitVec.xor"));
    }

    #[test]
    fn keep_call_order_even_when_the_fold_could_be_narrower() {
        let inputs = "fn seed(x: bits[8] id=901) -> bits[8] {
  ret s: bits[8] = neg(x, id=902)
}
fn key(x: bits[8] id=903) -> bits[8] {
  ret k: bits[8] = not(x, id=904)
}
top fn f(x: bits[8] id=905) -> bits[8] {
  w0: bits[8] = invoke(x, to_apply=seed, id=1)
  a0: bits[8] = invoke(x, to_apply=key, id=2)";
        let source = fold_source(inputs, 192, false);
        let (_, body) = source.split_once("namespace ir_f\n").unwrap();
        // A result-first traversal would visit the accumulator call first.
        assert!(body.find("ir_seed").unwrap() < body.find("ir_key").unwrap());
    }

    #[test]
    fn builds_ready_array_pieces_before_later_elements() {
        // The suffix is ready before b. Both b and the result also need a.
        let first = ["b"; 32].join(", ");
        let last = ["a"; 33].join(", ");
        let ir = format!(
            "package pieces
top fn f(x: bits[8] id=1) -> (bits[8][65], bits[8]) {{
  a: bits[8] = neg(x, id=2)
  b: bits[8] = not(a, id=3)
  words: bits[8][65] = array({first}, {last}, id=4)
  ret result: (bits[8][65], bits[8]) = tuple(words, a, id=5)
}}"
        );
        let pkg = Parser::new(&ir).parse_and_validate_package().unwrap();
        let name = LeanModuleName::new("Pieces").unwrap();
        let module = export_ir_function(&pkg, None, &name).unwrap();
        let (before, after) = module.lean_source().split_once("let n3 :").unwrap();
        for len in [16, 17] {
            assert!(before.contains(&format!("#[{}].toVector", vec!["n2"; len].join(", "))));
        }
        assert!(before.contains("_root_.Vector.append "));
        assert!(after.contains(&format!("#[{}].toVector", ["n3"; 32].join(", "))));
    }

    #[test]
    fn pack_an_array_with_its_last_producer_at_the_group_boundary() {
        let mut ir = String::from("package lanes\ntop fn f(x: bits[8] id=1) -> bits[8][32] {\n");
        let mut lanes = Vec::new();
        for i in 0..32 {
            writeln!(ir, "k{i}: bits[8] = literal(value={i}, id={})", 2 * i + 2).unwrap();
            writeln!(ir, "v{i}: bits[8] = add(x, k{i}, id={})", 2 * i + 3).unwrap();
            lanes.push(format!("v{i}"));
        }
        writeln!(
            ir,
            "ret row: bits[8][32] = array({}, id=66)\n}}",
            lanes.join(", ")
        )
        .unwrap();
        let pkg = Parser::new(&ir).parse_and_validate_package().unwrap();
        let name = LeanModuleName::new("Lanes").unwrap();
        let module = export_ir_function(&pkg, None, &name).unwrap();
        // The array is the 65th binding. Splitting here would pass all
        // 32 words to a second definition just to build the vector.
        let source = module.lean_source();
        assert!(!source.contains("def xls_segment_"));
        assert!(source.contains("let n2 := BitVec.ofNat 8 0x0\n"));
    }

    #[test]
    fn keep_single_use_constructors_with_their_inputs() {
        // Two ordinary operations per element fill a group. The tuple or
        // inner array should not force the last lanes into a second leaf.
        for (ty, op) in [("(bits[8], bits[8])", "tuple"), ("bits[8][2]", "array")] {
            let mut ir = format!("package lanes\ntop fn f(x: bits[8] id=1) -> {ty}[32] {{\n");
            let mut lanes = Vec::new();
            for i in 0..32 {
                let id = 3 * i + 2;
                writeln!(ir, "k{i}: bits[8] = literal(value={i}, id={id})").unwrap();
                writeln!(ir, "v{i}: bits[8] = add(x, k{i}, id={})", id + 1).unwrap();
                writeln!(ir, "p{i}: {ty} = {op}(k{i}, v{i}, id={})", id + 2).unwrap();
                lanes.push(format!("p{i}"));
            }
            writeln!(
                ir,
                "ret row: {ty}[32] = array({}, id=98)\n}}",
                lanes.join(", ")
            )
            .unwrap();
            let pkg = Parser::new(&ir).parse_and_validate_package().unwrap();
            let name = LeanModuleName::new("Lanes").unwrap();
            let module = export_ir_function(&pkg, None, &name).unwrap();
            assert!(!module.lean_source().contains("def xls_segment_"));
        }
    }

    #[test]
    fn schedule_large_arrays_in_result_order_unless_they_can_have_effects() {
        // The last producer feeds the first and last lanes. It should be
        // emitted once, ahead of the first piece. Keep even unused values.
        for call in [false, true] {
            let mut ir = String::from(
                "package backwards
fn helper(x: bits[8] id=1) -> bits[8] {
  ret n: bits[8] = neg(x, id=2)
}
top fn f(x: bits[8] id=3) -> bits[8][65] {
  unused: bits[8] = not(x, id=4)
",
            );
            let op = if call {
                "invoke(x, to_apply=helper"
            } else {
                "neg(x"
            };
            let mut lanes = Vec::new();
            for i in 0..64 {
                writeln!(ir, "v{i}: bits[8] = {op}, id={})", i + 5).unwrap();
                lanes.push(format!("v{i}"));
            }
            lanes.reverse();
            writeln!(
                ir,
                "ret a: bits[8][65] = array({}, v63, id=69)\n}}",
                lanes.join(", ")
            )
            .unwrap();
            let pkg = Parser::new(&ir).parse_and_validate_package().unwrap();
            let (graph, order) = arrays::schedule(pkg.get_fn("f").unwrap()).unwrap();
            let producers = order
                .iter()
                .map(|&r| graph.get_node(r).text_id)
                .filter(|&id| id < 69)
                .collect::<Vec<_>>();
            let expected: Vec<_> = if call {
                (4..=68).collect()
            } else {
                (4..=68).rev().collect()
            };
            assert_eq!(producers, expected);
        }
    }

    #[test]
    fn splitting_arrays_does_not_raise_lean_limits() {
        // Counting the extra pieces and joins as original nodes would
        // push this graph past the threshold for raising maxRecDepth.
        let params = (0..128)
            .map(|i| format!("x{i}: bits[8] id={}", i + 1))
            .collect::<Vec<_>>()
            .join(", ");
        let mut ir = format!("package limits\ntop fn f({params}) -> bits[8][2048] {{\n");
        for i in 0..64 {
            writeln!(ir, "a{i}: bits[8] = add(x{i}, x{}, id={})", i + 64, i + 129).unwrap();
        }
        let words = (0..2048)
            .map(|i| format!("a{}", i % 64))
            .collect::<Vec<_>>()
            .join(", ");
        writeln!(ir, "ret words: bits[8][2048] = array({words}, id=193)\n}}").unwrap();
        let pkg = Parser::new(&ir).parse_and_validate_package().unwrap();
        let name = LeanModuleName::new("Limits").unwrap();
        let module = export_ir_function(&pkg, None, &name).unwrap();
        assert!(!module.lean_source().contains("set_option maxRecDepth"));
    }

    #[test]
    fn preparation_borrows_unchanged_helpers_and_lowers_extensions_privately() {
        // Lowering extended assigns local IDs 5 and 6, which plain already
        // uses. Check package-wide uniqueness before creating those nodes.
        let mut package = Parser::new(
            r#"package mixed
fn plain(x: bits[8] id=5) -> bits[8] {
  ret copy: bits[8] = identity(x, id=6)
}
fn extended(y: bits[8] id=3) -> bits[4] {
  ret encoded: bits[4] = ext_prio_encode(y, lsb_prio=false, id=4)
}
fn unused(z: bits[8] id=1) -> bits[8] {
  ret copy: bits[8] = identity(z, id=2)
}"#,
        )
        .parse_and_validate_package()
        .unwrap();
        package.get_fn_mut("unused").unwrap().ret_node_ref = None;
        let before = format!("{package:?}");
        let prepared = prepare_function_defs(&package, &["plain", "extended"]).unwrap();
        assert_eq!(prepared.len(), 2);
        let plain = prepared.iter().find(|f| f.name == "plain").unwrap();
        assert!(std::ptr::eq(
            plain.as_ref(),
            package.get_fn("plain").unwrap()
        ));
        let extended = prepared.iter().find(|f| f.name == "extended").unwrap();
        assert!(matches!(extended, Cow::Owned(_)));
        assert!(!extended.nodes.iter().any(|n| n.payload.is_extension_op()));
        assert_eq!(format!("{package:?}"), before);
        assert!(prepare_function_defs(&package, &["unused"]).is_err());
    }

    #[test]
    fn enclosing_exporter_owns_limits_for_helpers_and_packed_wrapper() {
        // Both signatures need elevated limits, and the caller needs more.
        let tuple = format!("({})", vec!["bits[1]"; 128].join(", "));
        let ir = format!(
            r#"package limits
fn helper(x: {tuple} id=1) -> {tuple} {{
  ret copied: {tuple} = identity(x, id=2)
}}
top fn caller(x: {tuple} id=3) -> ({tuple}, {tuple}) {{
  h: {tuple} = invoke(x, to_apply=helper, id=4)
  ret both: ({tuple}, {tuple}) = tuple(x, h, id=5)
}}"#
        );
        let pkg = Parser::new(&ir).parse_and_validate_package().unwrap();
        let name = LeanModuleName::new("Limits").unwrap();
        let module = export_ir_function(&pkg, None, &name).unwrap();
        let (header, defs) = module.lean_source().split_once("def ir_helper").unwrap();
        assert_eq!(
            header
                .lines()
                .filter(|line| line.starts_with("set_option") && !line.contains("linter"))
                .collect::<Vec<_>>(),
            [
                "set_option maxRecDepth 2580",
                "set_option synthInstance.maxSize 1034"
            ],
        );
        assert!(!defs.contains("set_option"));
        assert!(defs.contains("def evalPacked"));
    }

    #[test]
    fn block_roots_share_a_named_callee_and_use_block_operands() {
        let ir = r#"package helpers
fn scalar(x: bits[4] id=3) -> bits[8] {
  ret y: bits[8] = invoke(x, to_apply=widen, id=4)
}
fn lanes(a: bits[4][2] id=5) -> bits[8][2] {
  ret y: bits[8][2] = map(a, to_apply=widen, id=6)
}
fn widen(x: bits[4] id=1) -> bits[8] {
  ret y: bits[8] = sign_ext(x, new_bit_count=8, id=2)
}
fn update(rows: bits[8][2][2] id=13, outer: bits[1] id=14, v0: bits[1] id=15, value: bits[8] id=16) -> bits[8][2][2] {
  ret updated: bits[8][2][2] = array_update(rows, value, indices=[outer, v0], id=17)
}
top block consumer(x: bits[4], a: bits[4][2], y: bits[8], ys: bits[8][2]) {
  x: bits[4] = input_port(name=x, id=7)
  result: bits[8] = invoke(x, to_apply=scalar, id=8)
  y: () = output_port(result, name=y, id=9)
  a: bits[4][2] = input_port(name=a, id=10)
  many: bits[8][2] = invoke(a, to_apply=lanes, id=11)
  ys: () = output_port(many, name=ys, id=12)
}"#;
        let package = Parser::new(ir).parse_and_validate_package().unwrap();
        let helper_name = |name: &str| Ok(format!("Helpers.«{name}»"));
        let block = package.get_top_block().unwrap();
        let roots: Vec<_> = direct_function_references(block).into_iter().collect();
        let functions = prepare_function_defs(&package, &roots).unwrap();
        let mut defs = String::new();
        write_elaboration_limits(
            &mut defs,
            std::iter::once(&block.graph).chain(functions.iter().map(|f| &f.graph)),
        );
        for f in &functions {
            emit_function(&mut defs, f, &helper_name).unwrap();
        }
        let result = block.output_value(block.output_ports().next().unwrap());
        let P::Invoke { to_apply, operands } = &block.get_node(result).payload else {
            panic!("expected an invoke");
        };
        let expr = invoke_expr(
            helper_name(to_apply).unwrap(),
            operands.iter().map(|&r| {
                assert!(matches!(block.get_node(r).payload, P::InputPort { .. }));
                LeanOperand::Expression("x + 1".to_owned())
            }),
        );
        // Use the caller's operand names in the shared renderer. An explicit
        // row binder named v0 would capture the caller's inner index.
        let update = package.get_fn("update").unwrap();
        let rhs = LocalRenderer::Block
            .local_rhs(update, update.ret_node_ref.unwrap(), None, |r| {
                Ok::<_, std::convert::Infallible>(LeanOperand::Atom(
                    update.get_node(r).name.clone().unwrap(),
                ))
            })
            .unwrap();
        let mut module = format!(
            r#"-- SPDX-License-Identifier: Apache-2.0
import XlsynthLean.IR

namespace Example

{defs}def observe (x : BitVec 4) : BitVec 8 := {expr}

#guard observe 7 == 248
#guard Helpers.«lanes» #[1, 15].toVector == #[1, 255].toVector

abbrev Rows := Vector (Vector (BitVec 8) 2) 2

def update (rows : Rows) (outer v0 : BitVec 1) (value : BitVec 8) : Rows :=
  {rhs}

def rows : Rows := #[#[1, 2].toVector, #[3, 4].toVector].toVector
#guard update rows 0 0 9 == #[#[9, 2].toVector, #[3, 4].toVector].toVector
#guard update rows 0 1 9 == #[#[1, 9].toVector, #[3, 4].toVector].toVector

end Example
"#
        );
        crate::block::library_notation::add_to_module(&mut module);
        assert_eq!(module, include_str!("../tests/goldens/shared_helpers.lean"));
    }
}
