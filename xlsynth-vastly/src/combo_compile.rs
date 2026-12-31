// SPDX-License-Identifier: Apache-2.0

//! Lower flat combinational modules and elaborated clockless hierarchies
//! into the same assignment graph.

use std::collections::{BTreeMap, BTreeSet};

use crate::Result;
pub use crate::compiled_module::CasezArm;
pub use crate::compiled_module::CasezPattern;
pub use crate::compiled_module::CompiledFunction;
pub use crate::compiled_module::CompiledFunctionBody;
pub use crate::compiled_module::CompiledModule as CompiledComboModule;
pub use crate::compiled_module::FunctionAssign;
pub use crate::compiled_module::ModuleAssign;
pub use crate::compiled_module::Port;
pub use crate::compiled_module::PortDir;
use crate::sv_ast::ModuleItem;
use crate::sv_ast::ParsedModule;

pub fn compile_combo_module(src: &str) -> Result<CompiledComboModule> {
    let mut parsed = crate::sv_parser::parse_combo_module(src)?;
    parsed.items =
        crate::generate_constructs::elaborate_combo_items(src, &parsed.params, &parsed.items)?;

    lower_combo(parsed, /* reject_duplicates= */ false)
}

/// Elaborate a named combinational hierarchy without requiring a clock port.
pub fn compile_combo_module_with_top(src: &str, top: &str) -> Result<CompiledComboModule> {
    let modules = crate::sv_parser::parse_pipeline_modules(src, &BTreeSet::new())?;
    let parsed = crate::hierarchy::elaborate_top(src, top, &modules)?;
    lower_combo(parsed, /* reject_duplicates= */ true)
}

/// Compile assignments after generate and instance elaboration.
fn lower_combo(parsed: ParsedModule, reject_duplicates: bool) -> Result<CompiledComboModule> {
    let module_name = parsed.name;
    let items = parsed.items;
    let (input_ports, output_ports, mut decls) = crate::compiled_module::lower_ports(&parsed.ports);
    let mut functions: BTreeMap<String, CompiledFunction> = BTreeMap::new();
    let mut assigns: Vec<ModuleAssign> = Vec::new();

    crate::compiled_module::extend_decls_from_items(&items, &mut decls, reject_duplicates)?;

    for it in &items {
        match it {
            ModuleItem::Decl { .. } => {}
            ModuleItem::Assign {
                lhs,
                rhs,
                rhs_spanned,
                rhs_span,
                ..
            } => {
                assigns.push(crate::compiled_module::lower_assign(
                    lhs,
                    rhs,
                    rhs_spanned,
                    *rhs_span,
                    &decls,
                    true,
                )?);
            }
            ModuleItem::Function { func: f, .. } => {
                functions.insert(
                    f.name.clone(),
                    crate::compiled_module::lower_function(f, &decls, true)?,
                );
            }
            ModuleItem::AlwaysFf { .. } => {
                return Err(crate::Error::Parse(
                    "always_ff is not supported in combo modules".to_string(),
                ));
            }
            ModuleItem::Instance { .. } => {
                return Err(crate::Error::Parse(
                    "instances require compile_combo_module_with_top".into(),
                ));
            }
            ModuleItem::GenerateFor { .. } | ModuleItem::GenerateIf { .. } => {
                unreachable!("combo items should be elaborated")
            }
        }
    }

    Ok(CompiledComboModule {
        module_name,
        consts: parsed.params.clone(),
        input_ports,
        output_ports,
        decls,
        assigns,
        functions,
    })
}
