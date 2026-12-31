// SPDX-License-Identifier: Apache-2.0

//! Typecheck the unary callback of the DSLX map builtin in its lexical scope.

use super::callables::MapCallee;
use super::{
    BodyChecker, BodyKind, K, MAX_ELABORATION_DEPTH, MapScope, Param, Type, TypedExpr, TypedMap,
    compatible,
};
use crate::ast::{Expr, ForIterable, MapExpr};

/// The callback spelling determines how to construct the map's loop body.
enum MapCallback<'e, 'm> {
    Lambda(&'e MapExpr),
    CeilLog2,
    Named {
        expr: &'e Expr,
        name: &'e str,
        parametrics: &'e [Expr],
        callee: MapCallee<'m>,
    },
}

impl<'m> BodyChecker<'_, 'm> {
    /// Only the callback can be specialized explicitly on the builtin map.
    pub(super) fn check_map_parametrics(
        &self,
        name: &str,
        parametrics: &[Expr],
        is_local: impl FnOnce(&str) -> bool,
    ) -> Result<(), String> {
        if !parametrics.is_empty() && self.is_builtin_map(name, is_local)? {
            return Err(format!(
                "builtin 'map' expects 0 parametric arguments, got {}",
                parametrics.len()
            ));
        }
        Ok(())
    }

    /// Check the array in its caller's scope and the body as a function
    /// of one element. The result array keeps the input length.
    pub(super) fn map_lambda(&mut self, map: &MapExpr) -> Result<(Type, K), String> {
        self.check_map_names(map)?;
        let array = self.map_iterable(&map.iterable)?;
        self.map(array, MapCallback::Lambda(map))
    }

    pub(super) fn named_array_map(
        &mut self,
        expr: &Expr,
        args: &[Expr],
    ) -> Result<(Type, K), String> {
        let [array, callback] = args else {
            return Err(format!(
                "map expects an array and a callback, got {} arguments",
                args.len()
            ));
        };
        let Expr::Name(name) = callback else {
            return Err("map callback must be a named function or an inline lambda".into());
        };
        self.named_map(expr, name, &[], |checker| checker.map_array_operand(array))
    }

    pub(super) fn named_range_map(
        &mut self,
        expr: &Expr,
        target: &str,
        iterable: &ForIterable,
        callback: &str,
        parametrics: &[Expr],
    ) -> Result<(Type, K), String> {
        if !self.is_builtin_map(target, |target| self.has_local_name(target))? {
            return Err("this named map requires the built-in map".into());
        }
        self.named_map(expr, callback, parametrics, |checker| {
            checker.map_iterable(iterable)
        })
    }

    /// Resolve the callback before checking its operand. Only the builtin
    /// ceillog2, not a same-named helper, consumes its array at compile time.
    fn named_map(
        &mut self,
        expr: &Expr,
        name: &str,
        parametrics: &[Expr],
        operand: impl FnOnce(&mut Self) -> Result<TypedExpr, String>,
    ) -> Result<(Type, K), String> {
        let callee = self.map_callee(name, |head| self.has_local_name(head))?;
        if matches!(callee, MapCallee::Builtin("ceillog2")) && parametrics.is_empty() {
            let array = self.without_runtime_assertions(operand)?;
            return self.map(array, MapCallback::CeilLog2);
        }
        let array = operand(self)?;
        self.map(
            array,
            MapCallback::Named {
                expr,
                name,
                parametrics,
                callee,
            },
        )
    }

    fn map_array_operand(&mut self, expr: &Expr) -> Result<TypedExpr, String> {
        self.with_prepared_value(expr, |checker, expr| {
            checker.elaborate_result(expr, None, false)
        })
    }

    fn map_iterable(&mut self, iterable: &ForIterable) -> Result<TypedExpr, String> {
        // Range literals already reflect the callback's solved constraints.
        // As in DSLX, don't resize a materialized array to fit the callback.
        match iterable {
            ForIterable::Array(expr) => self.map_array_operand(expr),
            ForIterable::Range {
                start,
                limit,
                inclusive,
            } => {
                let range = self.scoped_range(start, limit, None, *inclusive, "map")?;
                self.materialize_range(range, "map range")
            }
        }
    }

    fn map(
        &mut self,
        array: TypedExpr,
        callback: MapCallback<'_, 'm>,
    ) -> Result<(Type, K), String> {
        let Type::Array { element, size } = &array.ty else {
            return Err(format!("map requires an array input, got {}", array.ty));
        };
        if *size == 0 {
            return Err("map requires a nonempty array".into());
        }
        let budget = match callback {
            MapCallback::Lambda(_) => "map lambda",
            MapCallback::Named { .. } | MapCallback::CeilLog2 => "map",
        };
        if self.replaying_body() {
            // Account for the callback parameter even if the body ignores it.
            let nodes = self
                .structs
                .type_shape(element, MAX_ELABORATION_DEPTH)?
                .ir_nodes;
            self.charge_expansion(budget, nodes)?;
        }
        let id = self.next_map;
        self.next_map += 1;
        let parameter = Param {
            location: Default::default(),
            name: format!("$map_element_{id}"),
            ty: element.as_ref().clone(),
        };
        let start = self.statements.len();
        let output = match callback {
            MapCallback::Lambda(map) => self.map_lambda_body(map, &parameter, id),
            MapCallback::CeilLog2 => {
                let size = *size;
                return self.map_ceillog2(array, &parameter.ty, size);
            }
            MapCallback::Named {
                expr,
                name,
                parametrics,
                callee,
            } => {
                // The implicit element call inherits the map's site. Keep its
                // assertion binding inside the loop, just like a lambda's.
                let mut call = self.map_element_call(callee, name, parametrics, &parameter)?;
                call.kind = self.guard_call(expr, call.kind)?;
                self.generated_expr(call)
            }
        };
        let bindings = self.take_pure_bindings(start);
        let output = output?;
        let ty = Type::array(output.ty.clone(), *size);
        let shape = self.structs.type_shape(&ty, MAX_ELABORATION_DEPTH)?;
        if self.replaying_body() {
            self.charge_expansion(budget, shape.ir_nodes)?;
        }
        Ok((
            ty,
            K::Map(Box::new(TypedMap::new(array, parameter, bindings, output))),
        ))
    }

    fn map_lambda_body(
        &mut self,
        map: &MapExpr,
        parameter: &Param,
        id: usize,
    ) -> Result<TypedExpr, String> {
        if let Some(ty) = &map.parameter_type {
            let ty = self.source_type(ty)?;
            if !compatible(&ty, &parameter.ty) {
                return Err(format!(
                    "map lambda parameter expects {ty}, got {}",
                    parameter.ty
                ));
            }
        }
        // Lambda-local bindings have function-local inference even when the
        // callback captures a loop element or accumulator.
        let outer_kind = std::mem::replace(&mut self.kind, BodyKind::Function);
        let outer_map = self.map_scope.replace(MapScope {
            id,
            outer_iterations: self.iteration_path.len(),
        });
        let outer_counted = std::mem::take(&mut self.in_counted_body);
        let mut saved = Vec::new();
        self.bind_scoped_value(
            &map.parameter,
            TypedExpr {
                ty: parameter.ty.clone(),
                kind: K::Name(parameter.name.clone()),
            },
            None,
            &mut saved,
        );
        let output = (|| {
            let result = map
                .result_type
                .as_ref()
                .map(|ty| self.source_type(ty))
                .transpose()?;
            self.scoped_result(&map.body, result.as_ref(), false)
        })();
        self.leave_scope(saved);
        self.in_counted_body = outer_counted;
        self.map_scope = outer_map;
        self.kind = outer_kind;
        output.map_err(|e| format!("map lambda body: {e}"))
    }
}
