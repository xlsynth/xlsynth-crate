// SPDX-License-Identifier: Apache-2.0

//! A group prints on one line if it fits. Otherwise its soft breaks become
//! newlines and nested groups choose independently. Only the renderer knows
//! the current column or the available page width.

use Doc::*;

/// Layout instructions over borrowed source text.
pub(super) enum Doc<'s> {
    Text(&'s str),
    Concat(Vec<Doc<'s>>),
    /// The string replaces the newline when the enclosing group fits.
    Soft(&'static str),
    Hard(usize),
    Nest(usize, Box<Doc<'s>>),
    Group(Box<Doc<'s>>),
    /// Move a term to a continuation line if it can fit there as a unit.
    /// Larger terms can break inside their own groups instead.
    Fill(Box<Doc<'s>>, usize),
    /// Prefer a stack of flat rows if every row fits. Otherwise break the
    /// rows internally and separate them with spaces.
    Rows(Vec<Doc<'s>>, usize),
    /// Align the second column when the extra padding stays below the limit.
    Columns(Vec<(Doc<'s>, Doc<'s>)>, usize),
}

impl Doc<'_> {
    pub(super) fn group(self) -> Self {
        Group(Box::new(self))
    }

    pub(super) fn nest(self, spaces: usize) -> Self {
        Nest(spaces, Box::new(self))
    }

    /// Hard breaks and multiline alternatives prevent flattening a parent.
    fn flat_width(&self) -> Option<usize> {
        match self {
            Text(s) if s.contains('\n') => None,
            Text(s) => Some(s.chars().count()),
            Soft(s) => Some(s.len()),
            Columns(rows, _) => {
                let mut width = rows.len().saturating_sub(1);
                for (label, value) in rows {
                    width += label.flat_width()? + value.flat_width()?;
                }
                Some(width)
            }
            Hard(_) | Rows(..) => None,
            Fill(doc, _) => Some(1 + doc.flat_width()?),
            Group(doc) | Nest(_, doc) => doc.flat_width(),
            Concat(items) => items.iter().map(Self::flat_width).sum(),
        }
    }

    pub(super) fn render(&self, width: usize) -> String {
        let mut printer = Printer {
            width,
            column: 0,
            out: String::new(),
        };
        printer.print(self, 0, false, 0);
        printer.out
    }
}

/// The only state shared by consecutive rendering decisions.
struct Printer {
    width: usize,
    column: usize,
    out: String,
}

impl Printer {
    fn write(&mut self, text: &str) {
        self.out.push_str(text);
        self.column = match text.rsplit_once('\n') {
            Some((_, last)) => last.chars().count(),
            None => self.column + text.chars().count(),
        };
    }

    fn newline(&mut self, lines: usize, indent: usize) {
        self.out.extend(std::iter::repeat_n('\n', lines));
        self.out.extend(std::iter::repeat_n(' ', indent));
        self.column = indent;
    }

    /// Include the unbreakable suffix in fit decisions, e.g. the comma
    /// following an expression or the opening brace after a signature.
    fn print(&mut self, doc: &Doc, indent: usize, flat: bool, suffix: usize) {
        match doc {
            Text(text) => self.write(text),
            Soft(text) if flat => self.write(text),
            Soft(_) => self.newline(1, indent),
            Hard(lines) => self.newline(*lines, indent),
            Columns(rows, limit) => {
                let padding = if flat {
                    Vec::new()
                } else {
                    column_padding(rows, self.width.saturating_sub(indent), *limit)
                };
                for (i, (label, value)) in rows.iter().enumerate() {
                    if i > 0 {
                        self.print(&Soft(" "), indent, flat, 0);
                    }
                    self.print(label, indent, flat, 0);
                    if !flat {
                        self.out.extend(std::iter::repeat_n(' ', padding[i]));
                        self.column += padding[i];
                    }
                    self.print(value, indent, flat, 0);
                }
            }
            Nest(n, inner) => self.print(inner, indent + n, flat, suffix),
            Fill(inner, offset) => {
                let next = indent + offset;
                if !flat
                    && inner.flat_width().is_some_and(|n| {
                        self.column + 1 + n + suffix > self.width && next + n + suffix <= self.width
                    })
                {
                    self.newline(1, next);
                    self.print(inner, next, true, suffix);
                } else {
                    self.write(" ");
                    self.print(inner, indent, flat, suffix);
                }
            }
            Group(inner) => {
                let fits = flat
                    || inner
                        .flat_width()
                        .is_some_and(|n| self.column + n + suffix <= self.width);
                self.print(inner, indent, fits, suffix);
            }
            Rows(rows, offset) => {
                let base = indent + offset;
                let fits = rows.iter().enumerate().all(|(i, row)| {
                    let start = if i == 0 && *offset == 0 {
                        self.column
                    } else {
                        base
                    };
                    let end = if i + 1 == rows.len() { suffix } else { 0 };
                    row.flat_width()
                        .is_some_and(|n| start + n + end <= self.width)
                });
                for (i, row) in rows.iter().enumerate() {
                    if i > 0 || *offset != 0 {
                        if fits {
                            self.newline(1, base);
                        } else {
                            self.write(" ");
                        }
                    }
                    self.print(row, if fits { base } else { indent }, fits, 0);
                }
            }
            Concat(items) => {
                for (i, item) in items.iter().enumerate() {
                    let tail = if !flat
                        && matches!(item, Group(_) | Rows(..) | Nest(..) | Concat(_) | Fill(..))
                    {
                        following_width(&items[i + 1..], suffix)
                    } else {
                        0
                    };
                    self.print(item, indent, flat, tail);
                }
            }
        }
    }
}

/// Stop at the next independent break opportunity.
fn following_width(items: &[Doc], suffix: usize) -> usize {
    let mut width = 0;
    for doc in items {
        match doc {
            Text(text) => width += text.chars().count(),
            Concat(parts) => return width + following_width(parts, 0),
            Group(inner) | Nest(_, inner) => {
                return width + following_width(std::slice::from_ref(inner.as_ref()), 0);
            }
            _ => return width,
        }
    }
    width + suffix
}

/// Only align contiguous single-line rows that still fit after padding.
fn column_padding(rows: &[(Doc, Doc)], available: usize, limit: usize) -> Vec<usize> {
    let mut padding = vec![0; rows.len()];
    let widths: Vec<_> = rows
        .iter()
        .map(|(label, value)| {
            let name = label.flat_width()?;
            let width = name + value.flat_width()?;
            (width <= available).then_some((name, width))
        })
        .collect();
    let mut offset = 0;
    for run in widths.split(Option::is_none) {
        let widest = run
            .iter()
            .flatten()
            .map(|&(name, _)| name)
            .max()
            .unwrap_or(0);
        if run
            .iter()
            .flatten()
            .all(|&(name, width)| widest - name < limit && width + widest - name <= available)
        {
            for (i, &(name, _)) in run.iter().flatten().enumerate() {
                padding[offset + i] = widest - name;
            }
        }
        offset += run.len() + 1;
    }
    padding
}
