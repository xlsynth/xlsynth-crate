// SPDX-License-Identifier: Apache-2.0

//! Evaluate BX functions and decode assertions from either PIR backend,
//! including checks in helpers shared by multiple unit tests.

use std::path::Path;
use std::sync::Arc;

use xlsynth_pir::IrValue;
use xlsynth_pir::ir::{Fn, Package, PackageMember, Type};
use xlsynth_pir::ir_eval::{FnEvalResult, eval_fn_in_package, eval_fn_in_package_value};
use xlsynth_pir::ir_values::{IrValuesFileKind, parse_ir_values_with_fields_and_limits};
use xlsynth_pir_compiler::{ExecutionOptions, PirFunctionCompiler};

use crate::ast::SourcePosition;
use crate::lower::{AssertionCatalog, lower_with_imports};
use crate::test_runner::{assertion_message, check_evaluation_layouts};
use crate::typed::value_layout_work;
use crate::{BxWarning, ImportOptions, ResetBehavior, bx_import, check, set_root_path};

/// Keep a failed check distinct from a backend or diagnostic error.
pub(crate) enum FunctionError {
    Runtime(String),
    Assertion {
        path: Arc<Path>,
        position: SourcePosition,
        message: String,
    },
}

impl AssertionCatalog {
    /// Token order determines the first failure. If it was an equality,
    /// its operand trace is necessarily the first failure-only trace.
    fn failure(&self, label: &str, trace: Option<String>) -> FunctionError {
        let Some(site) = self.sites.get(label) else {
            return FunctionError::Runtime(format!("unknown BX assertion '{label}'"));
        };
        let Some(message) = site.label.as_deref().map(assertion_message).or(trace) else {
            return FunctionError::Runtime("missing trace for failed assert_eq".into());
        };
        FunctionError::Assertion {
            path: Arc::clone(&site.path),
            position: site.position,
            message,
        }
    }

    /// Preserve call memoization for pure functions. Bounds hints alone are
    /// not assertion failures.
    pub(crate) fn interpret(
        &self,
        package: &Package,
        function: &Fn,
        args: &[IrValue],
    ) -> Result<IrValue, FunctionError> {
        if self.sites.is_empty() {
            return Ok(eval_fn_in_package_value(package, function, args));
        }
        match eval_fn_in_package(package, function, args) {
            FnEvalResult::Success(result) => Ok(result.value),
            FnEvalResult::Failure(result) => {
                if let Some(check) = result.assertion_failures.first() {
                    return Err(self.failure(
                        &check.label,
                        result.trace_messages.into_iter().next().map(|t| t.message),
                    ));
                }
                Ok(result.value)
            }
        }
    }

    /// Enable the failure-only equality trace as well as assertion events.
    pub(crate) fn run_compiled(
        &self,
        compiled: &PirFunctionCompiler,
        args: &[IrValue],
    ) -> Result<IrValue, FunctionError> {
        let result = compiled
            .run_ir_values_with_events(args, ExecutionOptions::new(Some(0), false))
            .map_err(|e| FunctionError::Runtime(e.to_string()))?;
        if let Some(check) = result.events.assertion_failures.first() {
            return Err(self.failure(
                &check.label,
                result
                    .events
                    .trace_messages
                    .into_iter()
                    .next()
                    .map(|t| t.message),
            ));
        }
        Ok(result.value)
    }
}

/// Execution engine for all calls to a prepared BX function.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FunctionEvalMode {
    /// Interpret the selected function and its callees in the linked package.
    #[default]
    PirInterp,
    /// Compile the function and its callees once with Cranelift.
    Jit,
}

/// The interpreter retains the package for calls. Native code owns its callees.
enum Backend {
    PirInterp { package: Package, entry: usize },
    Jit(Box<PirFunctionCompiler>),
}

/// A concrete BX function prepared for repeated calls with typed IR arguments.
pub struct FunctionEvaluator {
    names: Vec<String>,
    types: Vec<Type>,
    backend: Backend,
    assertions: AssertionCatalog,
    warnings: Vec<BxWarning>,
}

impl FunctionEvaluator {
    /// Select a public or private free function declared in the input file.
    /// The caller chooses whether to proceed in the presence of warnings.
    pub fn prepare(
        source: &str,
        path: &Path,
        options: &ImportOptions<'_>,
        package: Package,
        top: &str,
        mode: FunctionEvalMode,
    ) -> Result<Self, String> {
        let (root, imports) = bx_import::read(source, options, false)?;
        // The IR package also contains imports, externs and generated helpers.
        // Only a declaration in the original BX module can be an entry point.
        let declaration = root
            .functions
            .iter()
            .find(|f| f.name == top && f.receiver_type().is_none())
            .ok_or_else(|| format!("no BX free function named '{top}' in the input file"))?;
        if declaration.has_inferred_parametrics() || !declaration.callback_params.is_empty() {
            return Err(format!(
                "cannot evaluate parametric function '{top}' directly; select a non-parametric wrapper"
            ));
        }
        let mut checked = check::check_sources_with_roots(
            &root,
            imports,
            options,
            check::CheckRoots::Function(top),
            |_| {},
            None,
        )
        .map_err(bx_import::diagnostic)?;
        set_root_path(&mut checked, path);
        let lowered = lower_with_imports(&checked, package, ResetBehavior::default(), |_| {})?;
        let (entry, function) = lowered
            .resolve_function_with_index(top)
            .ok_or_else(|| format!("missing lowered BX function '{top}'"))?;
        check_evaluation_layouts(&lowered.package, function)?;

        // Even parameter names can change when they are reserved words in IR.
        let names = declaration.params.iter().map(|p| p.name.clone()).collect();
        let types = function.param_nodes().map(|p| p.ty.clone()).collect();
        let backend = match mode {
            FunctionEvalMode::PirInterp => Backend::PirInterp {
                package: lowered.package,
                entry,
            },
            FunctionEvalMode::Jit => {
                let compiled =
                    PirFunctionCompiler::compile_package_function(&lowered.package, &function.name)
                        .map_err(|error| format!("cannot JIT function '{top}': {error}"))?;
                Backend::Jit(Box::new(compiled))
            }
        };
        Ok(Self {
            names,
            types,
            backend,
            assertions: lowered.assertions,
            warnings: checked.warnings,
        })
    }

    /// Warnings from checking the source and its BX dependencies.
    pub fn warnings(&self) -> &[BxWarning] {
        &self.warnings
    }

    /// Parse an `.irvals` file, binding named records in BX parameter order
    /// and using the lowered types to disambiguate empty arrays.
    pub fn parse_inputs(&self, text: &str) -> Result<Vec<IrValue>, String> {
        // The signature has already passed the materialization checks. Allow
        // one outer tuple and a word per unit of layout work. A small floor
        // keeps ordinary wrong-width inputs on the type diagnostic path.
        let max_bits = self
            .types
            .iter()
            .map(value_layout_work)
            .fold(0, usize::saturating_add)
            .saturating_mul(64)
            .max(check::MAX_TYPE_SIZE);
        let records = parse_ir_values_with_fields_and_limits(
            text,
            self.names.iter().map(String::as_str).zip(&self.types),
            check::MAX_ELABORATION_DEPTH + 1,
            max_bits,
        )
        .map_err(|error| error.to_string())?;
        if records.kind() == IrValuesFileKind::Named && self.names.iter().any(|name| name == "_") {
            return Err("use positional tuples for a function with discarded parameters".into());
        }
        records
            .into_positional_values(&self.names)
            .map_err(|error| error.to_string())
    }

    /// Check one argument tuple against the signature and return the typed
    /// result.
    pub fn evaluate(&self, tuple: &IrValue) -> Result<IrValue, String> {
        let IrValue::Tuple(args) = tuple else {
            return Err(format!("expected an argument tuple, got {}", tuple.type_()));
        };
        if args.len() != self.types.len() {
            return Err(format!(
                "argument count mismatch: expected {}, got {}",
                self.types.len(),
                args.len()
            ));
        }
        for ((name, expected), arg) in self.names.iter().zip(&self.types).zip(args.iter()) {
            let actual = arg.type_();
            if actual != *expected {
                return Err(format!(
                    "type mismatch for parameter '{name}': expected {expected}, got {actual}"
                ));
            }
        }

        match &self.backend {
            Backend::PirInterp { package, entry } => {
                let PackageMember::Function(function) = &package.members[*entry] else {
                    unreachable!("prepared BX entry is a function");
                };
                self.assertions.interpret(package, function, args)
            }
            Backend::Jit(compiled) => self.assertions.run_compiled(compiled, args),
        }
        .map_err(|error| match error {
            FunctionError::Runtime(message) => message,
            FunctionError::Assertion {
                path,
                position,
                message,
            } => format!(
                "{}:{}:{}: {message}",
                path.display(),
                position.line,
                position.column
            ),
        })
    }
}
