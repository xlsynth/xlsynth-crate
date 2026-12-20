// SPDX-License-Identifier: Apache-2.0

//! Relocate frozen DSLX modules for native imports and restore source-level
//! identifiers and positions when they cross back into BX.

use std::cell::Cell;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use tempfile::TempDir;
use xlsynth::dslx::ImportData;

use super::XlsRunfiles;
use super::{OutlineGraph, SourceModule};
use crate::parser::source_bytes::{RelocatedSource, SourceColumns, relocate_dslx_imports};

/// Source identity and positions before injecting private import components.
struct SourceMap {
    logical: PathBuf,
    columns: SourceColumns,
    mangled_physical: String,
    mangled_logical: String,
}

/// Private native import roots and the mapping back to the Rust snapshot.
pub(crate) struct NativeSourceFiles {
    stats: Rc<Cell<crate::ImportStats>>,
    directory: TempDir,
    roots: Vec<PathBuf>,
    namespace: String,
    mangled_prefix: String,
    mangled_directory: String,
    sources: BTreeMap<PathBuf, SourceMap>,
    subjects: BTreeSet<String>,
    collisions: BTreeMap<String, usize>,
    value_aliases: BTreeMap<String, BTreeMap<String, String>>,
    generation: usize,
    short_components: BTreeMap<String, String>,
    renamed_modules: Vec<(String, String)>,
    /// Escaped module identifiers used in native type specialization frames.
    typed_modules: BTreeMap<String, String>,
}

impl NativeSourceFiles {
    /// Namespacing twice keeps both native full and depot-stripped searches
    /// inside private module names, including when a source lives in CWD.
    pub(super) fn capture(graph: &OutlineGraph) -> Result<Self, String> {
        Self::capture_with_overrides(graph, BTreeMap::new())
    }

    /// Create an independent typechecking snapshot with selected source bodies
    /// replaced.
    pub(in crate::import_structs) fn capture_with_overrides(
        graph: &OutlineGraph,
        overrides: BTreeMap<String, Vec<u8>>,
    ) -> Result<Self, String> {
        let runfiles = XlsRunfiles::from_env();
        let (directory, namespace) = loop {
            let directory = tempfile::Builder::new()
                .prefix("bx_snapshot_")
                .rand_bytes(16)
                .tempdir()
                .map_err(|e| format!("creating DSLX source snapshot: {e}"))?;
            let name = directory
                .path()
                .file_name()
                .and_then(|s| s.to_str())
                .ok_or("DSLX snapshot directory must have a UTF-8 name")?;
            let namespace = format!("bxpkg_{name}");
            if !Path::new(&namespace).exists()
                && !runfiles.contains_prefix(&namespace)
                && graph.sources().all(|s| namespace_available(s, &namespace))
            {
                break (directory, namespace);
            }
        };
        let base = std::path::absolute(directory.path())
            .map_err(|e| format!("locating DSLX source snapshot: {e}"))?;
        // The C API takes filesystem bytes but exposes diagnostic and IR text
        // as lossy UTF-8. Use the same spelling for reverse source mappings.
        let base_text = base.to_string_lossy();
        let mangled_directory = mangle_scope_path(&base_text);
        let subjects: BTreeSet<_> = graph.sources().map(|s| s.subject.clone()).collect();
        let short_components = compact_components(
            &subjects,
            &graph.member_use_names,
            base_text.len() + 2 * namespace.len() + 22,
        )?;
        let mut files = Self {
            stats: Rc::clone(&graph.stats),
            directory,
            roots: Vec::new(),
            mangled_prefix: format!("{namespace}_{namespace}_"),
            namespace,
            mangled_directory,
            sources: BTreeMap::new(),
            subjects: BTreeSet::new(),
            collisions: BTreeMap::new(),
            value_aliases: BTreeMap::new(),
            generation: 0,
            short_components,
            renamed_modules: Vec::new(),
            typed_modules: BTreeMap::new(),
        };
        files.install(graph, &base, &overrides)?;
        Ok(files)
    }

    /// Extend a live context only if every installed module keeps its original
    /// location and meaning. Otherwise the caller creates a fresh snapshot.
    pub(in crate::import_structs) fn extend(
        &mut self,
        graph: &OutlineGraph,
    ) -> Result<bool, String> {
        let mut additions = BTreeSet::new();
        for source in graph.sources() {
            if self.subjects.contains(&source.subject) {
                // Private type witnesses depend on the exports and reserved
                // spellings of this particular graph.
                if self.value_aliases.get(&source.subject)
                    != graph.value_aliases.get(&source.subject)
                {
                    return Ok(false);
                }
            } else {
                if !namespace_available(source, &self.namespace) {
                    return Ok(false);
                }
                additions.insert(source.subject.clone());
            }
        }
        // Short component names are allocated against a whole graph. A new
        // graph may need one of those names as a module or use leaf.
        if !self.short_components.is_empty() {
            return Ok(false);
        }
        if !additions.is_empty() {
            let base = std::path::absolute(self.directory.path())
                .map_err(|e| format!("locating DSLX source snapshot: {e}"))?;
            let overhead = base.to_string_lossy().len() + 2 * self.namespace.len() + 22;
            if !compact_components(&additions, &graph.member_use_names, overhead)?.is_empty() {
                return Ok(false);
            }
            let roots = self.roots.len();
            self.install(graph, &base, &BTreeMap::new())?;
            // ImportData's search path is fixed at creation. A new mangled
            // filename collision may require another physical search root.
            if self.roots.len() != roots {
                return Ok(false);
            }
        }
        self.generation += 1;
        Ok(true)
    }

    /// Install in dependency order, leaving previously typechecked files
    /// intact.
    fn install(
        &mut self,
        graph: &OutlineGraph,
        base: &Path,
        overrides: &BTreeMap<String, Vec<u8>>,
    ) -> Result<(), String> {
        let namespace = &self.namespace;
        // XLS uses sanitized filenames in generated identifiers. Put paths
        // such as a/b.x and a_b.x in different roots so their sanitized
        // snapshot names also distinguish the two originals.
        for source in graph.sources() {
            if !self.subjects.insert(source.subject.clone()) {
                continue;
            }
            let encoded = encode_subject(&source.subject, &self.short_components);
            self.typed_modules.insert(
                escape_identifier(&format!("{namespace}.{namespace}.{encoded}")),
                escape_identifier(&source.subject),
            );
            let relative = format!("{}.x", encoded.replace('.', "/"));
            if encoded != source.subject {
                self.renamed_modules.push((encoded, source.subject.clone()));
            }
            let index = self
                .collisions
                .entry(mangle_scope_path(&relative))
                .or_default();
            if *index == self.roots.len() {
                self.roots.push(base.join(format!("root{index}")));
            }
            let physical = self.roots[*index]
                .join(namespace)
                .join(namespace)
                .join(relative);
            *index += 1;
            let bytes = overrides.get(&source.subject).unwrap_or(&source.source);
            let mut relocated =
                relocate_dslx_imports(bytes, namespace, &self.short_components, &self.subjects);
            if let Some(aliases) = graph.value_aliases.get(&source.subject) {
                self.value_aliases
                    .insert(source.subject.clone(), aliases.clone());
                for (original, alias) in aliases {
                    relocated.bytes.extend_from_slice(
                        format!("\npub type {alias} = {original};\n").as_bytes(),
                    );
                }
            }
            fs::create_dir_all(physical.parent().expect("snapshot source has a parent"))
                .and_then(|()| fs::write(&physical, &relocated.bytes))
                .map_err(|e| format!("writing frozen DSLX module '{}': {e}", source.subject))?;
            let logical = source.source_path.clone();
            let rendered_path = physical.to_string_lossy();
            self.sources.insert(
                PathBuf::from(rendered_path.as_ref()),
                SourceMap {
                    mangled_physical: mangle_scope_path(&rendered_path),
                    mangled_logical: mangle_scope_path(&logical.to_string_lossy()),
                    logical,
                    columns: relocated.columns,
                },
            );
        }
        self.renamed_modules
            .sort_by_key(|(encoded, _)| Reverse(encoded.len()));
        Ok(())
    }

    /// Native module names must be unique across checks. The random
    /// namespace is absent from all source text and is removed on export.
    pub(in crate::import_structs) fn probe_name(&self, name: &str) -> String {
        if self.generation == 0 {
            name.to_owned()
        } else {
            format!("0{}_{}_{name}", self.namespace, self.generation)
        }
    }

    pub(crate) fn import_data(&self) -> ImportData {
        let mut stats = self.stats.get();
        stats.native_contexts += 1;
        self.stats.set(stats);
        let paths: Vec<_> = self.roots.iter().map(PathBuf::as_path).collect();
        // Standard-library subjects are relocated like every other module.
        ImportData::new(Some(self.directory.path()), &paths)
    }

    /// Map the qualified name of a native declaration's owner back to its
    /// source module.
    pub(in crate::import_structs) fn original_subject(&self, native: &str) -> Option<&str> {
        let relative = native
            .strip_prefix(&self.namespace)?
            .strip_prefix('.')?
            .strip_prefix(&self.namespace)?
            .strip_prefix('.')?;
        self.renamed_modules
            .iter()
            .find(|(encoded, _)| encoded == relative)
            .map(|(_, subject)| subject.as_str())
            .or_else(|| self.subjects.get(relative).map(String::as_str))
    }

    pub(crate) fn native_source(&self, source: &str) -> String {
        String::from_utf8(self.relocate_source(source).bytes)
            .expect("inserting ASCII module paths preserves UTF-8")
    }

    pub(in crate::import_structs) fn relocate_source(&self, source: &str) -> RelocatedSource {
        relocate_dslx_imports(
            source.as_bytes(),
            &self.namespace,
            &self.short_components,
            &self.subjects,
        )
    }

    /// The exact native DSLX module name assigned to a captured subject.
    pub(crate) fn native_module_name(&self, subject: &str) -> String {
        format!(
            "{0}.{0}.{1}",
            self.namespace,
            encode_subject(subject, &self.short_components)
        )
    }

    pub(crate) fn logical_path(&self, physical: &Path) -> Option<&Path> {
        self.sources.get(physical).map(|s| s.logical.as_path())
    }

    #[cfg(test)]
    pub(super) fn physical_path(&self, logical: &Path) -> Option<&Path> {
        self.sources
            .iter()
            .find_map(|(path, source)| (source.logical == logical).then_some(path.as_path()))
    }

    pub(crate) fn original_column(&self, physical: &Path, line: usize, column: usize) -> usize {
        self.sources
            .get(physical)
            .map_or(column, |s| s.columns.original_column(line, column))
    }

    /// Restore native identifiers before IR parsing, including lambda capture
    /// scopes and loop-body references. Slash-delimited file_number paths
    /// stay available for source and column mapping after parsing.
    pub(crate) fn restore_ir_names(&self, text: &str) -> String {
        let mut text = self.restore_typed_names(text);
        if self.generation != 0 {
            text = text.replace(&self.probe_name(""), "");
        }
        if !text.contains(&self.namespace) {
            return text;
        }
        if text.contains(&self.mangled_directory) {
            let mut sources: Vec<_> = self.sources.values().collect();
            sources.sort_by_key(|s| Reverse(s.mangled_physical.len()));
            for source in sources {
                if text.contains(&source.mangled_physical) {
                    text = replace_location(
                        &text,
                        &source.mangled_physical,
                        &source.mangled_logical,
                        &source.columns,
                        true,
                    );
                }
            }
        }
        for (encoded, original) in &self.renamed_modules {
            text = text.replace(
                &format!("{}{}__", self.mangled_prefix, encoded.replace('.', "_")),
                &format!("{}__", original.replace('.', "_")),
            );
        }
        text.replace(&self.mangled_prefix, "")
    }

    /// Restore length-prefixed type specializations, including ones embedded
    /// in synthetic loop-body names.
    fn restore_typed_names(&self, text: &str) -> String {
        let namespace = escape_identifier(&self.namespace);
        if !text.contains(&namespace) {
            return text.to_owned();
        }
        const PREFIX: &str = "_0T__";
        let mut parts = text.split(PREFIX);
        let mut result = String::with_capacity(text.len());
        result.push_str(parts.next().unwrap_or_default());
        // A synthetic loop name can join an ordinary caller and a specialized
        // callee. A frame-like spelling in the caller must not consume the
        // callee's prefix. DSLX escapes literal underscores in typed
        // identifiers.
        for part in parts {
            result.push_str(PREFIX);
            if let Some((name, tail)) = self.restore_typed_name(part, &namespace) {
                result.push_str(&name);
                result.push_str(tail);
            } else {
                result.push_str(part);
            }
        }
        result
    }

    /// A typed name frames its module, scope, function, and each T/V binding.
    fn restore_typed_name<'a>(
        &self,
        mut rest: &'a str,
        namespace: &str,
    ) -> Option<(String, &'a str)> {
        let mut result = String::new();
        for convention in ["itok__", "pnext__"] {
            if let Some(tail) = rest.strip_prefix(convention) {
                result.push_str(convention);
                rest = tail;
                break;
            }
        }
        for separator in ["", "_", "_"] {
            let (identifier, tail) = take_frame(rest.strip_prefix(separator)?)?;
            result.push_str(separator);
            let restored = self.restore_identifier(identifier, namespace);
            push_frame(&mut result, restored.as_deref().unwrap_or(identifier));
            rest = tail;
        }
        let mut separator = "__";
        while let Some(binding) = rest.strip_prefix(separator) {
            let Some(kind) = binding.chars().next().filter(|c| matches!(c, 'T' | 'V')) else {
                break;
            };
            let Some((payload, tail)) = take_frame(&binding[1..]) else {
                break;
            };
            result.push_str(separator);
            result.push(kind);
            if kind == 'T' && payload.contains(namespace) {
                push_frame(
                    &mut result,
                    &self.restore_type_identifiers(payload, namespace),
                );
            } else {
                push_frame(&mut result, payload);
            }
            rest = tail;
            separator = "_";
        }
        Some((result, rest))
    }

    /// The nominal type tags for enums, structs, procs, sums, and modules are
    /// followed by a framed owner. Only replace exact snapshot owners. The
    /// first four also frame the declaration name, which for a generated
    /// lambda capture struct can include a source span.
    fn restore_type_identifiers(&self, mut ty: &str, namespace: &str) -> String {
        let mut result = String::new();
        while let Some(index) = ty.find(['e', 'r', 'p', 'z', 'd']) {
            let tag = ty.as_bytes()[index];
            result.push_str(&ty[..=index]);
            ty = &ty[index + 1..];
            if let Some((owner, tail)) = take_frame(ty)
                && let Some(original) = self.typed_modules.get(owner)
            {
                push_frame(&mut result, original);
                ty = tail;
                if tag != b'd'
                    && let Some((name, tail)) = take_frame(ty)
                {
                    let restored = self.restore_identifier(name, namespace);
                    push_frame(&mut result, restored.as_deref().unwrap_or(name));
                    ty = tail;
                }
            }
        }
        result.push_str(ty);
        result
    }

    /// Decode only identifiers containing this snapshot's escaped namespace.
    fn restore_identifier(&self, escaped: &str, namespace: &str) -> Option<String> {
        if let Some(original) = self.typed_modules.get(escaped) {
            return Some(original.clone());
        }
        if !escaped.contains(namespace) {
            return None;
        }
        let mut bytes = Vec::new();
        let mut rest = escaped.as_bytes();
        while let Some((&byte, tail)) = rest.split_first() {
            if byte.is_ascii_alphanumeric() {
                bytes.push(byte);
                rest = tail;
            } else if byte == b'_' {
                let (hex, tail) = tail.split_at_checked(2)?;
                bytes.push(u8::from_str_radix(std::str::from_utf8(hex).ok()?, 16).ok()?);
                rest = tail;
            } else {
                return None;
            }
        }
        let decoded = String::from_utf8(bytes).ok()?;
        let restored = self.restore_source_text(decoded.clone());
        (restored != decoded).then(|| escape_identifier(&restored))
    }

    /// Restore filenames, one-based source positions, and module names in
    /// native errors, including filenames containing spaces.
    pub(crate) fn remap_diagnostic(&self, message: String) -> String {
        self.restore_ir_names(&self.restore_source_text(message))
    }

    /// Restore source locations and qualified module names in unescaped text.
    fn restore_source_text(&self, mut message: String) -> String {
        let mut paths: Vec<_> = self.sources.iter().collect();
        paths.sort_by_key(|(physical, _)| Reverse(physical.as_os_str().len()));
        for (physical, source) in paths {
            let filename = physical.to_str().expect("UTF-8 snapshot path");
            if message.contains(filename) {
                message = replace_location(
                    &message,
                    filename,
                    &source.logical.to_string_lossy(),
                    &source.columns,
                    false,
                );
            }
        }
        for (encoded, original) in &self.renamed_modules {
            message = message
                .replace(&format!("{0}.{0}.{encoded}", self.namespace), original)
                .replace(
                    &format!("{0}::{0}::{1}", self.namespace, encoded.replace('.', "::")),
                    &original.replace('.', "::"),
                );
        }
        message
            .replace(&format!("{0}.{0}.", self.namespace), "")
            .replace(&format!("{0}::{0}::", self.namespace), "")
    }
}

/// Keep private relocation names distinct from original source spellings.
fn namespace_available(source: &SourceModule, namespace: &str) -> bool {
    !source.subject.contains(namespace)
        && !source.source_path.to_string_lossy().contains(namespace)
        && !source
            .source
            .windows(namespace.len())
            .any(|w| w == namespace.as_bytes())
}

/// Read a length-prefixed payload without crossing the end of an IR identifier.
fn take_frame(text: &str) -> Option<(&str, &str)> {
    let digits = text.bytes().take_while(u8::is_ascii_digit).count();
    let (count, rest) = text.split_at(digits);
    if count.is_empty() || (digits > 1 && count.starts_with('0')) {
        return None;
    }
    let (payload, tail) = rest
        .strip_prefix('_')?
        .split_at_checked(count.parse().ok()?)?;
    payload
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
        .then_some((payload, tail))
}

fn push_frame(result: &mut String, payload: &str) {
    result.push_str(&payload.len().to_string());
    result.push('_');
    result.push_str(payload);
}

/// DSLX escapes each non-alphanumeric byte as an underscore and two hex digits.
fn escape_identifier(text: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut escaped = String::new();
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() {
            escaped.push(char::from(byte));
        } else {
            escaped.push('_');
            escaped.push(char::from(HEX[usize::from(byte >> 4)]));
            escaped.push(char::from(HEX[usize::from(byte & 15)]));
        }
    }
    escaped
}

fn encode_subject(subject: &str, short: &BTreeMap<String, String>) -> String {
    subject
        .split('.')
        .map(|c| short.get(c).map_or(c, String::as_str))
        .collect::<Vec<_>>()
        .join(".")
}

/// An import reached through a stripped depot root or a runfiles manifest
/// can contain a logical component longer than a native filename. Assign
/// disjoint short module identifiers only where the snapshot needs them.
fn compact_components(
    subjects: &BTreeSet<String>,
    member_use_names: &BTreeSet<String>,
    path_overhead: usize,
) -> Result<BTreeMap<String, String>, String> {
    // Include space for the terminating NUL and the ".x" extension.
    let path_limit = if cfg!(target_os = "macos") {
        1023
    } else {
        4095
    };
    let mut short = BTreeMap::new();
    let mangled: Vec<_> = subjects.iter().map(|s| s.replace('.', "_")).collect();
    let mut serial = 0;
    for subject in subjects {
        let mut components: Vec<_> = subject.split('.').collect();
        components.sort_by_key(|part| Reverse(part.len()));
        let mut length = encode_subject(subject, &short).len() + path_overhead;
        for part in components {
            if short.contains_key(part) {
                continue;
            }
            if part.len() <= 240 && length <= path_limit {
                break;
            }
            let alias = loop {
                let next = format!("Q{serial}");
                serial += 1;
                if !member_use_names.contains(&next)
                    && mangled.iter().all(|name| !name.contains(&next))
                {
                    break next;
                }
            };
            if alias.len() >= part.len() {
                break;
            }
            short.insert(part.to_owned(), alias);
            length = encode_subject(subject, &short).len() + path_overhead;
        }
        if length > path_limit {
            return Err(
                "DSLX snapshot import path is too long (check TMPDIR and module depth)".into(),
            );
        }
    }
    Ok(short)
}

/// Mirror the scope substitutions in native MangleDslxName.
fn mangle_scope_path(path: &str) -> String {
    let mut mangled = String::with_capacity(path.len());
    for ch in path.chars() {
        match ch {
            '>' | '<' | '/' | ':' | '-' | '.' => mangled.push('_'),
            ',' => mangled.push_str("__"),
            ' ' => { /* Spaces are removed from native scope names. */ }
            _ => mangled.push(ch),
        }
    }
    mangled
}

/// Read one one-based line and column after a filename or the span separator.
fn position(text: &str, start: char, sep: char) -> Option<(usize, usize, &str)> {
    let text = text.strip_prefix(start)?;
    let (line, rest) = text.split_once(sep)?;
    if line.is_empty() || !line.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let end = rest.bytes().take_while(u8::is_ascii_digit).count();
    let column: usize = rest[..end].parse().ok()?;
    let line: usize = line.parse().ok()?;
    Some((line.checked_sub(1)?, column.checked_sub(1)?, &rest[end..]))
}

/// Replace a filename, remapping a following position or span if present.
fn replace_location(
    text: &str,
    from: &str,
    to: &str,
    columns: &SourceColumns,
    mangled: bool,
) -> String {
    let sep = if mangled { '_' } else { ':' };
    let range = if mangled { '_' } else { '-' };
    let mut result = String::new();
    let mut rest = text;
    while let Some((before, tail)) = rest.split_once(from) {
        result.push_str(before);
        result.push_str(to);
        rest = tail;
        if let Some((line, column, tail)) = position(rest, sep, sep) {
            result.push_str(&format!(
                "{sep}{}{sep}{}",
                line + 1,
                columns.original_column(line, column) + 1
            ));
            rest = tail;
            if let Some((line, column, tail)) = position(rest, range, sep) {
                result.push_str(&format!(
                    "{range}{}{sep}{}",
                    line + 1,
                    columns.original_column(line, column) + 1
                ));
                rest = tail;
            }
        }
    }
    result.push_str(rest);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_module_components_cannot_capture_a_member_use() -> Result<(), String> {
        let long = "m".repeat(260);
        let subject = format!("parent.{long}");
        let subjects = BTreeSet::from(["parent".into(), subject.clone()]);
        let member_names = BTreeSet::from(["Q0".into()]);
        let short = compact_components(&subjects, &member_names, 120)?;
        assert_eq!(encode_subject(&subject, &short), "parent.Q1");
        Ok(())
    }
}
