// SPDX-License-Identifier: Apache-2.0

//! Checks which lexical definitions a sibling expression reads during folding.

use crate::audit_contracts::AuditCase;
use crate::converter_contracts::{ContractCase, scalar_identity};
use std::fmt::Display;
use xlsynth_pir::{FnBuilder, IrValue, ir};

/// Returns the outer declaration and a block that evaluates to the inner value.
fn bindings(outer: impl Display, inner: impl Display, renamed: bool) -> (String, String) {
    let name = if renamed { "m" } else { "n" };
    (
        format!("let n = {outer};"),
        format!("{{ let {name} = {inner}; {name} }}"),
    )
}

/// Builds two differently scoped bindings and reads both in one expression.
/// The oracle resolves each operand by its binding, independent of its name.
pub(crate) fn generate(data: &[u8]) -> Result<ContractCase, String> {
    let byte = |i: usize| data.get(i).copied().unwrap_or_default();
    let flags = byte(2);
    let outer = data.get(3).copied().unwrap_or(2);
    let inner = data.get(4).copied().unwrap_or(7);
    let (outer_binding, block) = bindings(
        format_args!("u8:{outer}"),
        format_args!("u8:{inner}"),
        flags & 1 != 0,
    );
    let inner_block = format!("({block})");
    let inner_operand = (inner_block.as_str(), inner);
    let outer_operand = ("n", outer);
    // Either textual order is legal. In a constexpr consumer the converter
    // must also be able to resolve the outer use before the shadowing block.
    let ((lhs, left_value), (rhs, right_value)) = if flags & 2 == 0 {
        (inner_operand, outer_operand)
    } else {
        (outer_operand, inner_operand)
    };
    let (expression, value) = match byte(1) % 5 {
        0 => (
            format!("{lhs} + {rhs}"),
            left_value.wrapping_add(right_value),
        ),
        1 => (
            format!("{lhs} - {rhs}"),
            left_value.wrapping_sub(right_value),
        ),
        2 => (format!("{lhs} ^ {rhs}"), left_value ^ right_value),
        3 => (
            format!("({lhs} == {rhs}) as u8"),
            u8::from(left_value == right_value),
        ),
        _ => {
            let index = usize::from((flags >> 2) & 1);
            (
                format!("[{lhs}, {rhs}][u32:{index}]"),
                [left_value, right_value][index],
            )
        }
    };

    let (family, declarations, bindings, expected) = match byte(0) % 5 {
        0 => (
            "nested_scope_module_constant",
            format!("const K = {{ {outer_binding} {expression} }};\n"),
            "let observed = K;".into(),
            u16::from(value),
        ),
        1 => (
            "nested_scope_value_argument",
            "fn value<K: u8>() -> u8 { K }\n".into(),
            format!("{outer_binding}\n    let observed = value<{{{expression}}}>();"),
            u16::from(value),
        ),
        2 => (
            "nested_scope_type_dimension",
            String::new(),
            format!(
                "{outer_binding}\n    type Word = uN[(({expression}) as u32) + u32:1];\n    let observed = bit_count<Word>();"
            ),
            // Add one after widening to keep every generated dimension in 1..=256.
            u16::from(value) + 1,
        ),
        3 => (
            "nested_scope_runtime",
            String::new(),
            format!("{outer_binding}\n    let observed = {expression};"),
            u16::from(value),
        ),
        _ => (
            "nested_scope_local_constant",
            String::new(),
            format!("{outer_binding}\n    const K = {expression};\n    let observed = K;"),
            u16::from(value),
        ),
    };
    let source = format!(
        r#"{declarations}pub fn main(x: u16) -> u16 {{
    {bindings}
    x + (observed as u16)
}}
"#
    );
    let mut builder = FnBuilder::new("main");
    let x = builder
        .param("x", ir::Type::Bits(16))
        .map_err(|e| e.to_string())?;
    let literal = IrValue::make_ubits(16, u64::from(expected)).map_err(|e| e.to_string())?;
    let offset = builder.literal(literal).map_err(|e| e.to_string())?;
    let result = builder.add(x, offset).map_err(|e| e.to_string())?;
    let package = builder
        .build_package(result, "expected")
        .map_err(|e| e.to_string())?;
    Ok(ContractCase::single(family, source, package.to_string()))
}

/// Observes a folded bound through either a singleton array or the induction
/// variable of a one-iteration loop. The loop uses three-bit bounds so every
/// generated index selects a bit of the runtime input.
pub(crate) fn singleton_range(data: &[u8]) -> AuditCase {
    let flags = data.first().copied().unwrap_or_default();
    let bit_loop = flags & 2 != 0;
    let (ty, mask) = if bit_loop { ("u3", 7) } else { ("u8", 255) };
    let outer = data.get(1).copied().unwrap_or(1) & mask;
    let inner = data.get(2).copied().unwrap_or(2) & mask;
    let (binding, block) = bindings(
        format_args!("{ty}:{outer}"),
        format_args!("{ty}:{inner}"),
        flags & 1 != 0,
    );
    let (expression, value) = if flags & 4 == 0 {
        (format!("({block}) + n"), inner.wrapping_add(outer) & mask)
    } else {
        (format!("match false {{ true => {block}, _ => n }}"), outer)
    };
    let locals = format!("{binding}\n    let y = {expression};");
    let (case, assertion) = if bit_loop {
        let source = format!(
            r#"pub fn main(x: u8) -> u1 {{
    {locals}
    for (i, _) in y..=y {{ x[i+:u1] }}(u1:0)
}}
"#
        );
        let reference = format!(
            r#"package expected

top fn main(x: bits[8] id=1) -> bits[1] {{
  ret result: bits[1] = bit_slice(x, start={value}, width=1, id=2)
}}
"#
        );
        (
            ContractCase::single("nested_scope_range_loop", source, reference),
            format!("assert_eq(main(u8:{}), u1:1);", 1u8 << value),
        )
    } else {
        let source = format!(
            r#"pub fn main() -> u8 {{
    {locals}
    (y..=y)[0]
}}
"#
        );
        let reference = format!(
            r#"package expected

top fn main() -> bits[8] {{
  ret result: bits[8] = literal(value={value}, id=1)
}}
"#
        );
        (
            ContractCase::single("nested_scope_singleton_range", source, reference),
            format!("assert_eq(main(), u8:{value});"),
        )
    };
    let mut runtime_module = case.modules[0].clone();
    runtime_module.text.push_str(&format!(
        "#[test]\nfn literal_runtime() {{ {assertion} }}\n"
    ));
    AuditCase::BoundCall {
        case,
        runtime_module: Some(runtime_module),
    }
}

/// Requires a module assertion known to hold under lexical scoping to compile.
pub(crate) fn const_assert(data: &[u8]) -> ContractCase {
    let flags = data.first().copied().unwrap_or_default();
    let outer = flags & 2 != 0;
    let inner = flags & 4 == 0;
    let (binding, block) = bindings(outer, inner, flags & 1 != 0);
    let op = if inner == outer { "==" } else { "!=" };
    let source = format!(
        r#"const_assert!({{
    {binding}
    ({block}) {op} n
}});
pub fn main(x: u8) -> u8 {{ x }}
"#
    );
    ContractCase::single("nested_scope_const_assert", source, scalar_identity(8))
}

#[cfg(test)]
mod tests {
    use super::generate;
    use crate::audit_contracts::{AuditCase, generate_v20};
    use std::path::Path;
    use xlsynth::{DslxConvertOptions, IrPackage, XlsIrValue, convert_dslx_to_ir_text};

    #[test]
    fn singleton_range_oracles_follow_lexical_scope_and_bound_width()
    -> Result<(), Box<dyn std::error::Error>> {
        for (flags, outer, inner, expected) in [
            (0, 1, 2, 3),   // Singleton from the reduced sum.
            (0, 255, 2, 1), // Addition wraps at eight bits.
            (2, 7, 3, 2),   // The loop index wraps at three bits.
            (4, 1, 2, 1),   // Only the outer binding is live.
            (6, 7, 2, 7),
        ] {
            let AuditCase::BoundCall {
                case,
                runtime_module: Some(runtime),
            } = generate_v20(&[4, flags, outer, inner])?
            else {
                panic!("expected a range with both IR and bytecode checks");
            };
            let package = IrPackage::parse_ir(&case.expected_ir, None)?;
            let function = package.get_function("main")?;
            let assertion = if flags & 2 == 0 {
                assert_eq!(
                    function.interpret(&[])?,
                    XlsIrValue::make_ubits(8, expected)?
                );
                format!("assert_eq(main(), u8:{expected});")
            } else {
                for bit in 0..8 {
                    let input = XlsIrValue::make_ubits(8, 1 << bit)?;
                    assert_eq!(
                        function.interpret(&[input])?,
                        XlsIrValue::make_ubits(1, u64::from(bit == expected))?
                    );
                }
                format!("assert_eq(main(u8:{}), u1:1);", 1 << expected)
            };
            assert_eq!(
                runtime.text,
                format!(
                    "{}#[test]\nfn literal_runtime() {{ {assertion} }}\n",
                    case.modules[0].text
                )
            );
        }
        Ok(())
    }

    #[test]
    fn alpha_renaming_changes_only_the_inner_binding() -> Result<(), String> {
        let shadow = generate(&[])?;
        let renamed = generate(&[0, 0, 1])?;
        assert_eq!(
            shadow.modules[0].text,
            r#"const K = { let n = u8:2; ({ let n = u8:7; n }) + n };
pub fn main(x: u16) -> u16 {
    let observed = K;
    x + (observed as u16)
}
"#
        );
        assert_eq!(
            renamed.modules[0].text,
            shadow.modules[0]
                .text
                .replace("let n = u8:7; n", "let m = u8:7; m")
        );
        assert_eq!(shadow.expected_ir, renamed.expected_ir);
        Ok(())
    }

    #[test]
    fn consumers_observe_both_definitions_in_operand_order()
    -> Result<(), Box<dyn std::error::Error>> {
        // 250 + 7 wraps to 1 at the expression; the public addition is u16.
        for site in 0..5 {
            for (op, flags, value) in [
                (0, 0, 1u16),
                (1, 0, 13),
                (1, 2, 243),
                (2, 0, 253),
                (3, 0, 0),
                (4, 0, 7),
                (4, 4, 250),
                (4, 2, 250),
                (4, 6, 7),
            ] {
                let case = generate(&[site, op, flags, 250, 7])?;
                let package = IrPackage::parse_ir(&case.expected_ir, None)?;
                let function = package.get_function("main")?;
                // The alpha-renamed source exercises the same operation without
                // the known compiler bug in spelling-based environment lookup.
                let renamed = generate(&[site, op, flags | 1, 250, 7])?;
                assert_eq!(case.expected_ir, renamed.expected_ir);
                let converted = convert_dslx_to_ir_text(
                    &renamed.modules[0].text,
                    Path::new("sample.x"),
                    &DslxConvertOptions::default(),
                )?;
                let control_package = IrPackage::parse_ir(&converted.ir, None)?;
                let control = control_package.get_function("__sample__main")?;
                let offset = value + u16::from(site == 2);
                for x in [0u16, 42, u16::MAX] {
                    let args = [XlsIrValue::make_ubits(16, u64::from(x))?];
                    let expected = XlsIrValue::make_ubits(16, u64::from(x.wrapping_add(offset)))?;
                    assert_eq!(function.interpret(&args)?, expected);
                    assert_eq!(control.interpret(&args)?, expected);
                }
            }
        }
        Ok(())
    }
}
