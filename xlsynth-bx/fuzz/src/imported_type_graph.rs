// SPDX-License-Identifier: Apache-2.0

//! Compare BX import checking and port layouts to a native DSLX consumer.

use std::collections::HashMap;
use std::fmt::Write;
use std::fs;
use std::path::Path;

use xlsynth::dslx::{self, ImportData, MatchableModuleMember};
use xlsynth_bx::ast::Type;
use xlsynth_bx::{
    CheckedModule, ImportOptions, check_source_with_options, check_source_with_rust_imports,
};

/// The same source graph imported by a BX block and a DSLX function.
pub(super) struct TypeGraph {
    pub modules: [(&'static str, String); 3],
    pub bx: String,
    pub dslx: String,
    pub valid: bool,
    pub require_rust: bool,
    /// Public originals retain their module-qualified names in BX. Private
    /// originals can have a public alias or a generated layout name.
    pub public_structs: Vec<&'static str>,
}

/// A one-to-one correspondence between BX nominal types and native
/// declaration handles in one checked graph. Layout equality alone cannot
/// distinguish two identically declared structs in different modules.
#[derive(Default)]
struct Nominals {
    bx: HashMap<String, dslx::StructDef>,
    native: HashMap<dslx::StructDef, String>,
}

impl Nominals {
    /// Compare the fully checked types recursively, including field order.
    fn compare(
        &mut self,
        bx: &Type,
        native: &dslx::Type,
        checked: &CheckedModule,
        public: &[&str],
    ) -> Result<(), String> {
        match bx {
            Type::Bits { signed, width } if native.is_bits_like() == Some((*signed, *width)) => {
                Ok(())
            }
            Type::Bool if native.is_bits_like() == Some((false, 1)) => Ok(()),
            Type::Array { element, size }
                if native.is_array() && *size == native.get_array_size() =>
            {
                self.compare(element, &native.get_array_element_type(), checked, public)
            }
            Type::Tuple(members) => {
                let native_members = native
                    .tuple_members()
                    .ok_or_else(|| format!("expected DSLX tuple for {bx}, got {native}"))?;
                if native_members.len() != members.len() {
                    return Err(format!(
                        "tuple arity differs: BX {}, DSLX {}",
                        members.len(),
                        native_members.len()
                    ));
                }
                for (bx, native) in members.iter().zip(native_members) {
                    self.compare(bx, &native, checked, public)?;
                }
                Ok(())
            }
            Type::Named(name) if native.is_struct() => {
                let def = native.get_struct_def().map_err(|e| e.to_string())?;
                let origin = format!(
                    "{}::{}",
                    def.get_owner_module().get_name(),
                    def.get_identifier()
                );
                if public.contains(&origin.as_str()) && name != &origin {
                    return Err(format!("public struct {origin} became {name}"));
                }
                if let Some(previous) = self.bx.get(name) {
                    if previous != &def {
                        return Err(format!(
                            "BX struct {name} combines different DSLX declarations"
                        ));
                    }
                    return Ok(());
                }
                if let Some(previous) = self.native.get(&def) {
                    return Err(format!(
                        "DSLX struct {origin} became both {previous} and {name}"
                    ));
                }
                self.native.insert(def.clone(), name.clone());
                self.bx.insert(name.clone(), def.clone());
                let bx_def = checked
                    .structs()
                    .iter()
                    .find(|record| &record.name == name)
                    .ok_or_else(|| format!("missing BX definition for {name}"))?;
                if bx_def.fields.len() != native.get_struct_member_count() {
                    return Err(format!("struct {origin} field count differs"));
                }
                for (i, field) in bx_def.fields.iter().enumerate() {
                    let expected = def.get_member(i).get_name();
                    if field.name != expected {
                        return Err(format!(
                            "field {i} of {origin}: BX {}, DSLX {expected}",
                            field.name
                        ));
                    }
                    self.compare(
                        &field.ty,
                        &native.get_struct_member_type(i),
                        checked,
                        public,
                    )
                    .map_err(|error| format!("{origin}.{expected}: {error}"))?;
                }
                Ok(())
            }
            _ => Err(format!("type differs: BX {bx}, DSLX {native}")),
        }
    }
}

impl TypeGraph {
    pub(super) fn check(&self) -> Result<(), String> {
        let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
        for (name, source) in &self.modules {
            fs::write(dir.path().join(format!("{name}.x")), source).map_err(|e| e.to_string())?;
        }
        self.compare(dir.path()).map_err(|mut e| {
            for (name, source) in &self.modules {
                writeln!(e, "\n{name}.x:\n{source}").unwrap();
            }
            format!("{e}\nBX:\n{}\nDSLX:\n{}", self.bx, self.dslx)
        })
    }

    /// Compare acceptance first and inspect the ports of every accepted sample.
    fn compare(&self, path: &Path) -> Result<(), String> {
        let paths = [path];
        let options = ImportOptions {
            additional_search_paths: paths.to_vec(),
            ..Default::default()
        };
        let bx = match check_source_with_rust_imports(&self.bx, &options) {
            Ok(Some(module)) => Ok(module),
            Ok(None) if self.require_rust => return Err("graph required native checking".into()),
            Ok(None) => check_source_with_options(&self.bx, &options),
            Err(error) => Err(error),
        };
        let native = dslx::parse_and_typecheck(
            &self.dslx,
            "type_consumer.x",
            "type_consumer",
            &mut ImportData::new(None, &paths),
        );
        let (bx, native) = match (bx, native) {
            (Ok(bx), Ok(native)) if self.valid => (bx, native),
            // A graph or consumer generated to be invalid must be rejected by
            // both.
            (Err(_), Err(_)) if !self.valid => return Ok(()),
            (bx, native) => {
                return Err(format!(
                    "expected acceptance {}: BX error {:?}, DSLX error {:?}",
                    self.valid,
                    bx.err(),
                    native.err()
                ));
            }
        };
        let [block] = bx.blocks() else {
            return Err("missing BX consumer block".into());
        };
        let module = native.get_module();
        let function = (0..module.get_member_count())
            .find_map(|i| match module.get_member(i).to_matchable() {
                Some(MatchableModuleMember::Function(f)) if f.get_identifier() == "sample" => {
                    Some(f)
                }
                _ => None,
            })
            .ok_or("missing DSLX consumer function")?;
        if block.params.len() != function.get_param_count() {
            return Err(format!(
                "port count differs: BX {}, DSLX {}",
                block.params.len(),
                function.get_param_count()
            ));
        }
        let mut nominals = Nominals::default();
        let info = native.get_type_info();
        let mut compare = |name: &str, ty: &Type, annotation: dslx::TypeAnnotation| {
            let native = info
                .get_type_for_type_annotation(&annotation)
                .ok_or_else(|| format!("missing DSLX metadata for {name}"))?;
            nominals
                .compare(ty, &native, &bx, &self.public_structs)
                .map_err(|e| format!("{name}: {e}"))
        };
        for (i, port) in block.params.iter().enumerate() {
            compare(
                &port.name,
                &port.ty,
                function.get_param(i).get_type_annotation(),
            )?;
        }
        compare(
            "result",
            &block.result,
            function
                .get_return_type()
                .ok_or("missing DSLX result annotation")?,
        )
    }
}
