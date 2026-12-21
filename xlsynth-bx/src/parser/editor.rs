// SPDX-License-Identifier: Apache-2.0

//! Keep the offsets the parser normally discards. If editing stops a parse
//! early, the completed declarations and the lexer stream are still usable.

use super::{Parser, Token, dslx_tokens};
use crate::ast::SourceSpan;
use crate::{EditorIndex, EditorUse, parse_dslx_outline};
use std::path::Path;

fn spans(tokens: &[Token<'_>]) -> Vec<SourceSpan> {
    tokens
        .iter()
        .filter(|t| !t.text.is_empty())
        .map(|t| SourceSpan {
            start: t.start,
            end: t.start + t.text.len(),
        })
        .collect()
}

impl EditorIndex {
    /// Collect syntax independently of the importing root and file system.
    pub fn parse(source: &str, path: &Path) -> Result<Self, String> {
        if path.extension().is_some_and(|e| e == "x") {
            let mut index = Self {
                tokens: spans(&dslx_tokens(source)?),
                ..Self::default()
            };
            if let Ok(outline) = parse_dslx_outline(source) {
                for (name, module) in outline.imports {
                    index.imports.insert(name, EditorUse::DslxModule(module));
                }
                for path in outline.uses {
                    if let Some(name) = path.last() {
                        index.imports.insert(name.clone(), EditorUse::DslxUse(path));
                    }
                }
            }
            return Ok(index);
        }
        let mut parser = Parser::new(source, false).map_err(String::from)?;
        // Save the original spans before parsing can split a combined ">>".
        parser.navigation = Some(Box::new(Self {
            tokens: spans(&parser.tokens),
            ..Self::default()
        }));
        // Diagnostics are published separately, including for unfinished uses.
        let _ = parser.module_with_imports(None);
        Ok(*parser.navigation.take().expect("navigation enabled"))
    }
}

impl Parser<'_> {
    pub(super) fn record_item(&mut self, start: usize, test: bool) {
        if let Some(index) = &mut self.navigation {
            index.item_ends.insert(start, self.pos);
            if test {
                index.tests.insert(start);
            }
        }
    }

    pub(super) fn record_angles(&mut self) {
        if let Some(close) = self.type_arguments_end(self.pos)
            && let Some(index) = &mut self.navigation
        {
            index.angles.insert(self.pos, close);
        }
    }
}
