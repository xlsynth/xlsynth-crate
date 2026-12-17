// SPDX-License-Identifier: Apache-2.0

//! Remove only selected BX register initializers, without printing an AST.

use std::collections::HashSet;

use super::{Dialect, scan};
use crate::ast::{Module, SourceSpan, Stmt};

/// Collect actual comments, not comment-like text inside a literal.
fn comments(source: &str) -> Result<Vec<SourceSpan>, String> {
    let mut spans = Vec::new();
    scan(source, Dialect::Bx, None, |_| {}, |span| spans.push(span))?;
    Ok(spans)
}

/// Keep every line break. Only pad the last line if a comment or another
/// statement follows, so deleting an initializer adds no trailing spaces.
fn preserve_layout(out: &mut String, removed: &str, pad_last_line: bool) {
    out.extend(removed.chars().filter(|c| matches!(c, '\n' | '\r')));
    if pad_last_line {
        let last = removed.rsplit(['\n', '\r']).next().unwrap_or_default();
        out.extend(last.chars().map(|c| if c == '\t' { '\t' } else { ' ' }));
    }
}

/// Splice ordered, non-overlapping parser ranges. The semicolon replaces
/// the space before `=` (or `=` itself); comments keep their original column.
fn splice(source: &str, edits: &[SourceSpan]) -> Result<String, String> {
    if edits.is_empty() {
        return Ok(source.to_owned());
    }
    let original = comments(source)?;
    let mut remaining = original.iter().peekable();
    let mut out = String::with_capacity(source.len());
    let mut cursor = 0;
    for &SourceSpan { start, end } in edits {
        // Do not strip indentation when the '=' starts its own line.
        let trimmed = source[..start].trim_end_matches([' ', '\t']);
        let semicolon = if trimmed.ends_with('\n') {
            start
        } else {
            trimmed.len()
        };
        out.push_str(&source[cursor..semicolon]);
        out.push(';');
        cursor = semicolon + 1;
        while let Some(comment) = remaining.next_if(|c| c.start < end) {
            if comment.start < start {
                continue;
            }
            preserve_layout(&mut out, &source[cursor..comment.start], true);
            out.push_str(&source[comment.start..comment.end]);
            cursor = comment.end;
        }
        let rest = source[end..].trim_start_matches([' ', '\t']);
        let align = !rest.is_empty() && !rest.starts_with(['\n', '\r']);
        preserve_layout(&mut out, &source[cursor..end], align);
        cursor = end;
    }
    out.push_str(&source[cursor..]);
    let after = comments(&out)?;
    if original
        .iter()
        .map(|s| &source[s.start..s.end])
        .ne(after.iter().map(|s| &out[s.start..s.end]))
    {
        return Err("reset rewrite changed BX comments".into());
    }
    Ok(out)
}

/// Return the edited source and the AST it must parse to. Consume the
/// original module so a failed edit can't leave a partially updated AST.
pub(crate) fn remove_initializers(
    mut module: Module,
    top: &str,
    mut names: HashSet<&str>,
) -> Result<(String, Module), String> {
    let block = module
        .blocks
        .iter_mut()
        .find(|b| b.name == top)
        .ok_or_else(|| format!("missing BX declaration for '{top}'"))?;
    let source = block.source.as_ref().ok_or("missing BX source ranges")?;
    let mut edits = Vec::new();
    for &(index, span) in &source.reset_initializers {
        let Stmt::Reg { name, reset, .. } = &mut block.statements[index] else {
            return Err("reset range does not identify a register".into());
        };
        if names.remove(name.as_str()) {
            *reset = None;
            edits.push(span);
        }
    }
    if !names.is_empty() {
        return Err("could not locate the entire proved reset set in BX source".into());
    }
    let text = splice(&source.file.text, &edits)?;
    Ok((text, module))
}

/// Compare the edited syntax to the expected AST, ignoring only the source
/// snapshots and byte offsets that move when an initializer is deleted.
pub(crate) fn verify(mut expected: Module, mut actual: Module) -> Result<(), String> {
    strip_source_ranges(&mut expected);
    strip_source_ranges(&mut actual);
    if actual != expected {
        return Err("BX rewrite changed more than the proved register initializers".into());
    }
    Ok(())
}

fn strip_source_ranges(module: &mut Module) {
    for function in &mut module.functions {
        function.source = None;
    }
    for block in module
        .blocks
        .iter_mut()
        .chain(module.invariants.iter_mut().map(|i| &mut i.block))
    {
        block.source = None;
        for rule in &mut block.validity {
            rule.data.span = SourceSpan { start: 0, end: 0 };
            rule.guard.span = SourceSpan { start: 0, end: 0 };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_module_tracking;

    #[test]
    fn comments_exclude_quoted_markers() -> Result<(), String> {
        let text = r#"assert!(true, "// not a /* comment */"); /* keep */ // τέλος"#;
        let actual: Vec<_> = comments(text)?
            .into_iter()
            .map(|span| &text[span.start..span.end])
            .collect();
        assert_eq!(actual, ["/* keep */", "// τέλος"]);
        Ok(())
    }

    #[test]
    fn edits_follow_parsed_expressions_not_semicolons_or_assignment_text() -> Result<(), String> {
        let source = r#"block pipe(clk) -> (u8, u8) {
    reg first: u8 = { let a = u8:1; a };
    reg other: u8 = u8:0;
    reg last: u8=/*x*/u8:2;
    first := other;
    other := last;
    last := first;
    (first, last)
}"#;
        let module = parse_module_tracking(source, true)?;
        let (edited, expected) =
            remove_initializers(module, "pipe", HashSet::from(["last", "first"]))?;
        assert_eq!(
            edited,
            source
                .replace(" = { let a = u8:1; a }", "")
                .replace("=/*x*/u8:2;", ";/*x*/")
        );
        // Location differences are harmless; an unrelated write is not.
        let wrong = edited.replace("first := other;", "first := first;");
        assert!(verify(expected.clone(), parse_module_tracking(&wrong, false)?).is_err());
        verify(expected, parse_module_tracking(&edited, true)?)
    }

    #[test]
    fn never_rewrite_only_a_subset_of_the_requested_names() -> Result<(), String> {
        let source = "block hold(clk) -> bool { reg q: bool = false; q := q; q }";
        let module = parse_module_tracking(source, true)?;
        assert!(remove_initializers(module, "hold", HashSet::from(["q", "missing"])).is_err());
        Ok(())
    }
}
