// SPDX-License-Identifier: Apache-2.0

//! Associate frontend diagnostics with byte ranges in the original BX sources.

use std::path::{Path, PathBuf};

use crate::ast::{SourcePosition, SourceSpan};
use crate::{BxWarning, BxWarningKind};

/// The severity assigned by the BX frontend before applying CLI warning policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiagnosticSeverity {
    Error,
    Warning,
}

/// A diagnostic against a particular file in a source snapshot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceDiagnostic {
    pub file: PathBuf,
    /// Half-open UTF-8 byte offsets in the file, when available.
    pub span: Option<SourceSpan>,
    pub message: String,
    pub severity: DiagnosticSeverity,
}

impl SourceDiagnostic {
    pub(crate) fn error(path: &Path, message: String) -> Self {
        Self {
            file: path.to_owned(),
            span: None,
            message,
            severity: DiagnosticSeverity::Error,
        }
    }

    /// Use the warning's native source position and the original token
    /// spelling.
    pub(crate) fn from_warning(warning: &BxWarning, root: &Path, source: &str) -> Self {
        let declaration = warning
            .declaration
            .rsplit("::")
            .next()
            .unwrap_or(&warning.declaration);
        let span = warning.position.and_then(|position| {
            let start = byte_offset(source, position)?;
            let spelling = match warning.kind {
                BxWarningKind::UselessStructSplat => "..",
                BxWarningKind::CombinationalBlock
                | BxWarningKind::MissingBlockTiming
                | BxWarningKind::StaticSlices
                | BxWarningKind::LocalLetAsConst => declaration,
            };
            source[start..].starts_with(spelling).then_some(SourceSpan {
                start,
                end: start + spelling.len(),
            })
        });
        Self {
            file: warning.file.as_deref().unwrap_or(root).to_owned(),
            span,
            message: format!(
                "[{}] {}",
                warning.kind.name(),
                warning.message_for_declaration(declaration)
            ),
            severity: DiagnosticSeverity::Warning,
        }
    }
}

/// Translate the parser's one-based character position to a source byte offset.
pub(crate) fn byte_offset(source: &str, position: SourcePosition) -> Option<usize> {
    let line = position.line.checked_sub(1)?;
    let start = if line == 0 {
        0
    } else {
        source.match_indices('\n').nth(line - 1)?.0 + 1
    };
    let text = source[start..].split('\n').next()?;
    let column = position.column.checked_sub(1)?;
    let index = text
        .char_indices()
        .map(|(i, _)| i)
        .chain([text.len()])
        .nth(column)?;
    Some(start + index)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::Path;

    use super::*;
    use crate::{ImportOptions, analyze_source, parse_module};

    #[test]
    fn syntax_ranges_cover_the_token_or_end_of_file() {
        for (source, token) in [
            ("/* λ */ fn f(x u8) {}", "u8"),
            ("fn f(x: u8", ""),
            ("fn f() -> u8 { € }", "€"),
            ("fn f(x u8) {} use unfinished::", ""),
        ] {
            let checked = analyze_source(
                source,
                Path::new("root.bx"),
                &ImportOptions::default(),
                &BTreeMap::new(),
            );
            assert_eq!(
                parse_module(source).unwrap_err(),
                checked.parsed.unwrap_err().message
            );
            let [diagnostic] = checked.diagnostics.as_slice() else {
                panic!("expected one syntax error");
            };
            let start = if token.is_empty() {
                source.len()
            } else {
                source.find(token).unwrap()
            };
            assert_eq!(
                diagnostic.span,
                Some(SourceSpan {
                    start,
                    end: start + token.len()
                })
            );
        }
    }

    #[test]
    fn function_let_error_covers_its_initializer_after_a_valid_binding() {
        let source = "fn callee(x: u16) -> u16 { x }\nfn f() -> u8 { let ok = u8:3; let y = callee(ok); ok }";
        let result = analyze_source(
            source,
            Path::new("root.bx"),
            &ImportOptions::default(),
            &BTreeMap::new(),
        );
        let [error] = result.diagnostics.as_slice() else {
            panic!("{result:?}")
        };
        assert_eq!(error.severity, DiagnosticSeverity::Error);
        let span = error.span.expect("function initializer has a span");
        assert_eq!(&source[span.start..span.end], "callee(ok)");
    }

    #[test]
    fn undriven_hardware_points_to_its_declaration_in_the_imported_file() {
        let directory = tempfile::tempdir().unwrap();
        let file = directory.path().join("device.bx");
        for declaration in ["reg q: u8;", "let q: u8;"] {
            let source = format!("pub block stage(clk, x:u8) -> u8 {{ {declaration} q }}");
            let result = analyze_source(
                "use device;",
                &directory.path().join("root.bx"),
                &ImportOptions::default(),
                &BTreeMap::from([(file.clone(), source.clone())]),
            );
            let [error] = result.diagnostics.as_slice() else {
                panic!("{result:?}")
            };
            assert_eq!(error.file, file);
            assert_eq!(error.severity, DiagnosticSeverity::Error);
            let span = error.span.expect("register or wire declaration has a span");
            assert_eq!(&source[span.start..span.end], declaration);
        }
    }

    #[test]
    fn loop_wire_errors_point_to_the_declaration_or_driver() {
        for (driver, expected) in [("", "let q: u8;"), ("q = true;", "q = true;")] {
            let source = format!(
                "block b(clk, xs: u8[2]) -> u8[2] {{ unroll_map! x in xs {{ let q: u8; {driver} q }} }}"
            );
            let result = analyze_source(
                &source,
                Path::new("root.bx"),
                &ImportOptions::default(),
                &BTreeMap::new(),
            );
            let [error] = result.diagnostics.as_slice() else {
                panic!("{result:?}")
            };
            assert_eq!(error.severity, DiagnosticSeverity::Error);
            let span = error.span.unwrap();
            assert_eq!(&source[span.start..span.end], expected);
        }
    }

    #[test]
    fn declaration_validation_errors_belong_to_the_imported_file() {
        let directory = tempfile::tempdir().unwrap();
        let file = directory.path().join("device.bx");
        for source in [
            "#![require_define_before_use]\ntype Pair = (Word, Word); pub type Word = u8;",
            "pub const map = true;",
        ] {
            let result = analyze_source(
                "use device;",
                &directory.path().join("root.bx"),
                &ImportOptions::default(),
                &BTreeMap::from([(file.clone(), source.into())]),
            );
            let [error] = result.diagnostics.as_slice() else {
                panic!("{result:?}")
            };
            assert_eq!(error.file, file);
            assert_eq!(error.severity, DiagnosticSeverity::Error);
        }
    }

    #[test]
    fn warnings_use_the_original_imported_buffer_and_local_spelling() {
        let directory = tempfile::tempdir().unwrap();
        let file = directory.path().join("device.bx");
        let source = "// λ\npub block leaf(x:u8) -> u8 { x }";
        let result = analyze_source(
            "use device;",
            &directory.path().join("root.bx"),
            &ImportOptions::default(),
            &BTreeMap::from([(file.clone(), source.into())]),
        );
        let [warning] = result.diagnostics.as_slice() else {
            panic!("{result:?}")
        };
        assert_eq!(warning.file, file);
        assert_eq!(warning.severity, DiagnosticSeverity::Warning);
        let span = warning.span.expect("block name has a span");
        assert_eq!(&source[span.start..span.end], "leaf");
    }
}
