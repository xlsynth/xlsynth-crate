// SPDX-License-Identifier: Apache-2.0

//! Evaluate ordinary BX functions using their source parameter names and
//! lowered PIR layouts, without a test harness or a clocked interface.

use std::path::Path;

use xlsynth_pir::IrValue;
use xlsynth_pir::ir::{Package, PackageMember, Type};
use xlsynth_pir::ir_eval::eval_fn_in_package_value;
use xlsynth_pir::ir_values::parse_ir_values_with_fields_and_limits;
use xlsynth_pir_compiler::PirFunctionCompiler;

use crate::lower::lower_with_imports;
use crate::test_runner::check_evaluation_layouts;
use crate::typed::value_layout_work;
use crate::{BxWarning, ImportOptions, ResetBehavior, bx_import, check, set_root_path};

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
        parse_ir_values_with_fields_and_limits(
            text,
            self.names.iter().map(String::as_str).zip(&self.types),
            check::MAX_ELABORATION_DEPTH + 1,
            max_bits,
        )
        .and_then(|records| records.into_positional_values(&self.names))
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

        // BX free functions are pure. Linking also rejects effects in all
        // reachable DSLX and extern bodies, so value-only evaluation suffices.
        match &self.backend {
            Backend::PirInterp { package, entry } => {
                let PackageMember::Function(function) = &package.members[*entry] else {
                    unreachable!("prepared BX entry is a function");
                };
                Ok(eval_fn_in_package_value(package, function, args))
            }
            Backend::Jit(compiled) => compiled.run_ir_values(args).map_err(|e| e.to_string()),
        }
    }
}
