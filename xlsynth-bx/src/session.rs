// SPDX-License-Identifier: Apache-2.0

//! Share DSLX dependencies across independently checked BX modules.

use crate::import_structs::{NativeSession, SourceCache};
use crate::{CheckedModule, ImportOptions, ResetBehavior, bx_import, check, compile_checked};
use xlsynth_pir::ir::Package;

/// Native DSLX work performed while checking one BX module.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImportStats {
    /// Fresh libxls import contexts, including isolated annotation checks.
    pub native_contexts: usize,
    /// Native typechecks of the generated nominal export declarations.
    pub declaration_checks: usize,
    /// Private binding-inference resolvers created for a native graph.
    pub inference_probes: usize,
}

/// A batch of BX compilations against one immutable DSLX source tree.
///
/// Lookup results (including misses) and DSLX modules are captured lazily.
/// Keep the source tree, working directory and runfiles fixed during the batch.
/// Start a new session after edits or to change search paths or the standard
/// library. BX input text and BX libraries are parsed anew on every call.
///
/// The native frontend retains checked imports and generated probes until
/// the session is dropped or its context is discarded. Checked modules can be
/// lowered independently, even after the session is dropped. Concrete struct
/// calls use a separate context for at most eight compatible batches.
pub struct CompilationSession<'a> {
    options: ImportOptions<'a>,
    sources: SourceCache,
    native: NativeSession,
}

impl<'a> CompilationSession<'a> {
    /// Start an empty session with fixed import resolution options.
    pub fn new(options: &ImportOptions<'a>) -> Self {
        Self {
            options: options.clone(),
            sources: SourceCache::default(),
            native: NativeSession::default(),
        }
    }

    /// Like [`crate::check_source_with_options`], retaining the DSLX snapshot
    /// for subsequent checks. Warnings belong to the returned module.
    pub fn check_source(&mut self, source: &str) -> Result<CheckedModule, String> {
        self.check_with_imports(source, |_| {})
    }

    /// Import work for the most recent check or compilation, including failed
    /// attempts. All counts are zero before the first check.
    pub fn last_import_stats(&self) -> ImportStats {
        self.native.stats.get()
    }

    /// Observe the imported call batches while their native graph is live.
    fn check_with_imports(
        &mut self,
        source: &str,
        on_import: impl FnMut(xlsynth::dslx::TypecheckedModule),
    ) -> Result<CheckedModule, String> {
        self.native.stats.set(ImportStats::default());
        let (module, imports) =
            bx_import::read_in_session(source, &self.options, &mut self.sources, &mut self.native)?;
        check::check_sources_with_roots(
            &module,
            imports,
            &self.options,
            check::CheckRoots::Module,
            on_import,
            None,
        )
        .map_err(bx_import::diagnostic)
    }

    /// Like [`crate::compile_with_options`], including package verification
    /// and treating warnings as errors.
    pub fn compile(
        &mut self,
        source: &str,
        package: Package,
        reset: ResetBehavior,
    ) -> Result<Package, String> {
        compile_checked(self.check_source(source)?, package, reset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::import_structs::probe_function;
    use std::collections::BTreeSet;
    use std::error::Error;
    use std::fs;
    use xlsynth::dslx::Function;

    /// Follow the actual compiled probe through its DSLX root into shared.x.
    fn shared_definition(
        session: &mut CompilationSession<'_>,
        root: &str,
        block: &str,
    ) -> Result<Function, Box<dyn Error>> {
        let source = format!(
            "use {root}::run; pub block {block}(clk, x: u32) -> u32 {{
                reg q: u32 = 0; q := run(x); q
            }}"
        );
        let mut batch = None;
        session.check_with_imports(&source, |checked| batch = Some(checked))?;
        let batch = batch.ok_or("missing DSLX batch")?;
        let graph = batch
            .get_type_info()
            .build_function_call_graph(&batch.get_module())?;
        let root = graph
            .get_callee(&probe_function(&batch)?, 0)
            .ok_or("missing root")?;
        let shared = graph.get_callee(&root, 0).ok_or("missing dependency")?;
        assert_eq!(shared.get_identifier(), "double");
        Ok(shared)
    }

    #[test]
    fn concrete_batches_do_not_inherit_ordinary_invocations() -> Result<(), Box<dyn Error>> {
        let dir = tempfile::tempdir()?;
        fs::write(
            dir.path().join("words.x"),
            r#"
pub struct Word<N: u32> { data: uN[N] }
fn inner<N: u32>(x: uN[N]) -> u32 { N + (x as u32) }
pub fn ordinary<N: u32>(x: uN[N]) -> u32 { inner(x) }
pub fn read<N: u32>(x: Word<N>) -> u32 { inner(x.data) }
"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let mut session = CompilationSession::new(&options);
        session.check_source("use words; pub block A(clk, x: u8) -> u32 { words::ordinary(x) }")?;
        let mut batch = None;
        session.check_with_imports(
            "use words; pub block B(clk, x: words::Word<16>) -> u32 { words::read(x) }",
            |checked| batch = Some(checked),
        )?;
        let batch = batch.ok_or("missing concrete batch")?;
        let graph = batch
            .get_type_info()
            .build_function_call_graph(&batch.get_module())?;
        let read = graph
            .get_callee(&probe_function(&batch)?, 0)
            .ok_or("missing read")?;
        let inner = graph.get_callee(&read, 0).ok_or("missing inner")?;
        let info = batch
            .get_type_info_for_module(&inner.get_body().get_owner_module())
            .ok_or("missing words type info")?;
        let sites = info
            .get_all_invocation_callee_data(&inner)
            .ok_or("missing sites")?;
        let mut widths = BTreeSet::new();
        for i in 0..sites.len() {
            let bindings = sites
                .get(i)
                .and_then(|site| site.callee_bindings())
                .ok_or("missing bindings")?;
            widths.insert(
                bindings
                    .get_binding(0)
                    .ok_or("missing width")?
                    .1
                    .to_string(),
            );
        }
        assert_eq!(widths, BTreeSet::from(["u32:16".to_owned()]));
        Ok(())
    }

    #[test]
    fn distinct_roots_reuse_the_same_native_declaration() -> Result<(), Box<dyn Error>> {
        let dir = tempfile::tempdir()?;
        fs::write(
            dir.path().join("shared.x"),
            "pub fn double(x: u32) -> u32 { x + x }",
        )?;
        for root in ["left", "right"] {
            fs::write(
                dir.path().join(format!("{root}.x")),
                "import shared; pub fn run(x: u32) -> u32 { shared::double(x) }",
            )?;
        }
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let mut session = CompilationSession::new(&options);
        let first = shared_definition(&mut session, "left", "First")?;
        let second = shared_definition(&mut session, "right", "Second")?;
        let third = shared_definition(&mut session, "left", "Third")?;
        // These handles keep the native ASTs alive. Pointer identity
        // distinguishes a cache hit from an equivalent reparse.
        assert!(first.is_same_definition(&second));
        assert!(first.is_same_definition(&third));
        let mut fresh = CompilationSession::new(&options);
        assert!(!first.is_same_definition(&shared_definition(&mut fresh, "left", "Fresh")?));
        Ok(())
    }
}
