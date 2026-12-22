// SPDX-License-Identifier: Apache-2.0

//! Shared lexical subset of LEF and DEF. Keep strings opaque, in particular
//! when a quoted property contains semicolons or keywords.

use anyhow::{Context, Result, bail, ensure};

/// Borrow tokens from the current input with one token of lookahead.
/// Skipping a routing section requires no allocation.
pub(super) struct Tokens<'a> {
    rest: &'a str,
    peek: Option<&'a str>,
}

impl<'a> Tokens<'a> {
    pub fn new(text: &'a str) -> Self {
        Self {
            rest: text,
            peek: None,
        }
    }

    /// Skip whitespace and comments at token boundaries.
    pub fn next(&mut self) -> Result<Option<&'a str>> {
        if let Some(token) = self.peek.take() {
            return Ok(Some(token));
        }
        self.rest = self.rest.trim_start();
        while self.rest.starts_with('#') {
            self.rest = self
                .rest
                .split_once('\n')
                .map_or("", |(_, tail)| tail.trim_start());
        }
        let len = match self.rest.as_bytes().first() {
            None => return Ok(None),
            Some(b'(' | b')' | b';' | b'+') => 1,
            Some(_) => word_len(self.rest)?,
        };
        let (token, rest) = self.rest.split_at(len);
        self.rest = rest;
        Ok(Some(token))
    }

    pub fn take(&mut self) -> Result<&'a str> {
        self.next()?.context("unexpected end of input")
    }

    /// Consume an optional token, leaving any other token for the caller.
    pub fn eat(&mut self, expected: &str) -> Result<bool> {
        let token = self.next()?;
        if token == Some(expected) {
            return Ok(true);
        }
        self.peek = token;
        Ok(false)
    }

    pub fn expect(&mut self, expected: &str) -> Result<()> {
        let actual = self.take()?;
        ensure!(
            actual == expected,
            "expected '{expected}', found '{actual}'"
        );
        Ok(())
    }

    /// Read the remainder of one semicolon-terminated statement.
    pub fn statement(&mut self) -> Result<Vec<&'a str>> {
        let mut items = Vec::new();
        loop {
            match self.take()? {
                ";" => return Ok(items),
                item => items.push(item),
            }
        }
    }

    pub fn skip_statement(&mut self) -> Result<()> {
        while self.take()? != ";" {}
        Ok(())
    }

    /// Skip a named section, even if it contains nested END statements.
    pub fn skip_section(&mut self, name: &str) -> Result<()> {
        while let Some(t) = self.next()? {
            if t == "END" && self.eat(name)? {
                return Ok(());
            }
        }
        bail!("missing END {name}")
    }
}

/// An escaped separator belongs to the name. Quoted property values may
/// include punctuation, whitespace and escaped quotes.
fn word_len(text: &str) -> Result<usize> {
    let bytes = text.as_bytes();
    let quoted = text.starts_with('"');
    let mut end = usize::from(quoted);
    while end < bytes.len() {
        match bytes[end] {
            b'\\' if end + 1 < bytes.len() => end += 2,
            b'"' if quoted => return Ok(end + 1),
            c if !quoted && (c.is_ascii_whitespace() || matches!(c, b'(' | b')' | b';' | b'#')) => {
                break;
            }
            _ => end += 1,
        }
    }
    ensure!(!quoted, "unterminated quoted string");
    Ok(end)
}
