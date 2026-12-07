// SPDX-License-Identifier: Apache-2.0

//! Deterministic Verilog and SystemVerilog emission for the file-owned AST.

use std::fmt::Write;

use crate::VastFile;
use crate::model::{
    AlwaysKind, BinaryOp, CaseStatement, Conditional, DataKind, Expr, ExprData, FileItem,
    FunctionData, GenerateLoop, Instantiation, IntegerTypeKind, LiteralValue, LogicState,
    MemberData, ModuleData, ModulePortDirection, PackageImport, ParameterKind,
    ParameterPortDeclaration, PortData, StatementData, SvArgument, TypeData, UnaryOp,
    VastAlwaysBase, VastDataType, VastFileType, VastFunction, VastStatementBlock,
};

/// Emits all file members in insertion order, with one terminating newline
/// each.
pub(crate) fn emit_file(file: &VastFile) -> String {
    let mut result = String::new();
    for item in &file.ast.file_items {
        match item {
            FileItem::Module(module) => {
                result.push_str(&emit_module(file, &file.ast.modules[module.0.index]));
            }
            FileItem::Include(path) => {
                write!(result, "`include \"{path}\"").expect("writing to String cannot fail");
            }
            FileItem::Import(import) => result.push_str(&emit_package_import(import)),
            FileItem::Comment(text) => result.push_str(&emit_comment(text)),
            FileItem::BlankLine => {
                // The common terminating newline below is the entire blank
                // line.
            }
        }
        result.push('\n');
    }
    result
}

/// Infallible builders retain logical names in the AST. Escape only at
/// emission.
fn emit_identifier(file: &VastFile, name: &str) -> String {
    if file.is_keyword(name) {
        format!("\\{name} ")
    } else {
        name.to_owned()
    }
}

/// Emits one expression with the same parenthesization rules as XLS VAST.
pub(crate) fn emit_expr(file: &VastFile, expr: Expr) -> String {
    match &file.ast.expressions[expr.0.index] {
        ExprData::Name { name, .. } => emit_identifier(file, name),
        ExprData::ExternalValue { package, name } => match package {
            Some(package) => format!("{package}::{name}"),
            None => name.clone(),
        },
        ExprData::Literal { text, .. } | ExprData::InlineVerilog { text } => text.clone(),
        ExprData::StringLiteral { value } => emit_string_literal(value),
        ExprData::TimeLiteral { magnitude, unit } => format!("{magnitude}{}", unit.suffix()),
        ExprData::Unary { op, arg } => {
            let operand = emit_expr(file, *arg);
            // Group negative decimal operands as unary expressions, e.g. -(-1).
            let needs_parentheses = precedence(file, *arg) < 12
                || operand.starts_with('-')
                || matches!(
                    file.ast.expressions[arg.0.index],
                    ExprData::Unary { .. } | ExprData::WidthCast { .. }
                );
            format!(
                "{}{}",
                unary_spelling(*op),
                parenthesize_if(operand, needs_parentheses)
            )
        }
        ExprData::Binary { op, lhs, rhs } => {
            let current_precedence = binary_precedence(*op);
            // IEEE 1800-2005 section 8.9, Table 8-3 specifies that binary
            // exponentiation (`**`), like the other binary operators here,
            // associates left-to-right; the ternary (`?:`) associates right.
            // Equal-precedence left children need no parentheses, while right
            // children must retain theirs.
            let lhs_text = parenthesize_if(
                emit_expr(file, *lhs),
                precedence(file, *lhs) < current_precedence || is_reduction(file, *lhs),
            );
            let rhs_text = parenthesize_if(
                emit_expr(file, *rhs),
                precedence(file, *rhs) <= current_precedence || is_reduction(file, *rhs),
            );
            format!("{lhs_text} {} {rhs_text}", binary_spelling(*op))
        }
        ExprData::Ternary {
            condition,
            consequent,
            alternate,
        } => {
            let render_operand =
                |operand| parenthesize_if(emit_expr(file, operand), precedence(file, operand) <= 0);
            format!(
                "{} ? {} : {}",
                render_operand(*condition),
                render_operand(*consequent),
                render_operand(*alternate)
            )
        }
        ExprData::Index { .. } | ExprData::Slice { .. } | ExprData::IndexedPartSelect { .. } => {
            let mut text = String::new();
            emit_select(file, expr, &mut text);
            text
        }
        ExprData::Concat {
            replication,
            elements,
        } => {
            let joined = join_expressions(file, elements);
            match replication {
                Some(count) => format!("{{{}{{{joined}}}}}", emit_expr(file, *count)),
                None => format!("{{{joined}}}"),
            }
        }
        ExprData::ArrayAssignmentPattern(elements) => {
            format!("'{{{}}}", join_expressions(file, elements))
        }
        ExprData::StructAssignmentPattern(members) => {
            let members = members
                .iter()
                .map(|(name, value)| format!("{name}: {}", emit_expr(file, *value)))
                .collect::<Vec<_>>()
                .join(", ");
            format!("'{{{members}}}")
        }
        ExprData::WidthCast { width, value } => emit_width_cast(file, *width, *value),
        ExprData::SigningCast { signed, value } => {
            let sign = if *signed { "signed" } else { "unsigned" };
            let value = emit_expr(file, *value);
            match file.file_type {
                VastFileType::SystemVerilog => format!("{sign}'({value})"),
                VastFileType::Verilog => format!("${sign}({value})"),
            }
        }
        ExprData::TypeCast { data_type, value } => emit_data_type_cast(file, *data_type, *value),
        ExprData::PosEdge(value) => format!("posedge {}", emit_expr(file, *value)),
        ExprData::NegEdge(value) => format!("negedge {}", emit_expr(file, *value)),
        ExprData::Macro { name, args } => match args {
            Some(arguments) => format!("`{name}({})", join_arguments(file, arguments)),
            None => format!("`{name}"),
        },
        ExprData::FunctionCall { name, args } => {
            format!("{name}({})", join_arguments(file, args))
        }
    }
}

/// Quotes and escapes a decoded string as a Verilog string literal.
fn emit_string_literal(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len() + 2);
    escaped.push('"');
    for character in value.chars() {
        match character {
            '"' => escaped.push_str("\\\""),
            '\\' => escaped.push_str("\\\\"),
            '\n' => escaped.push_str("\\n"),
            '\t' => escaped.push_str("\\t"),
            control if control.is_ascii_control() => {
                write!(escaped, "\\{:03o}", control as u32).expect("writing to String cannot fail");
            }
            _ => escaped.push(character),
        }
    }
    escaped.push('"');
    escaped
}

/// Emits an expression-width cast, preserving the upstream parenthesis rules.
fn emit_width_cast(file: &VastFile, width: Expr, value: Expr) -> String {
    let rendered_width = emit_expr(file, width);
    let needs_parentheses = !is_digits_or_identifier(&rendered_width);
    let rendered_width = parenthesize_if(rendered_width, needs_parentheses);
    format!("{rendered_width}'({})", emit_expr(file, value))
}

/// Emits a complete, syntactically valid casting type rather than a declaration
/// fragment.
fn emit_data_type_cast(file: &VastFile, data_type: VastDataType, value: Expr) -> String {
    match &file.ast.data_types[data_type.0.index] {
        TypeData::Scalar {
            signed,
            state: LogicState::FourState,
        } => {
            let cast = format!("logic'({})", emit_expr(file, value));
            if *signed {
                format!("signed'({cast})")
            } else {
                cast
            }
        }
        TypeData::Scalar {
            state: LogicState::TwoState,
            ..
        } => {
            format!(
                "{}'({})",
                emit_type(file, data_type),
                emit_expr(file, value)
            )
        }
        TypeData::BitVector { signed, .. } => {
            // The sign cast prevents parsers from treating a nested
            // type-reference cast as a type operand in comparisons. The target
            // preserves width, sign, and state.
            let sign = if *signed { "signed" } else { "unsigned" };
            format!(
                "{sign}'(type({})'({}))",
                emit_complete_type(file, data_type),
                emit_expr(file, value)
            )
        }
        TypeData::Integer { signed, kind } => {
            let keyword = kind.keyword();
            let cast = format!("{keyword}'({})", emit_expr(file, value));
            let default_signed = *kind != IntegerTypeKind::Time;
            if *signed == default_signed {
                cast
            } else if *signed {
                format!("signed'({cast})")
            } else {
                format!("unsigned'({cast})")
            }
        }
        TypeData::String => format!("string'({})", emit_expr(file, value)),
        TypeData::Extern { .. } => {
            format!(
                "{}'({})",
                emit_type(file, data_type),
                emit_expr(file, value)
            )
        }
        TypeData::PackedArray { .. } | TypeData::UnpackedArray { .. } => {
            unreachable!("array types must be rejected when constructing casts")
        }
    }
}

/// Returns the textual representation of a data type without its identifier.
pub(crate) fn emit_type(file: &VastFile, data_type: VastDataType) -> String {
    match &file.ast.data_types[data_type.0.index] {
        TypeData::String => "string".to_owned(),
        TypeData::Scalar { signed, state } => match state {
            LogicState::FourState if *signed => "signed".to_owned(),
            LogicState::FourState => String::new(),
            LogicState::TwoState if *signed => "bit signed".to_owned(),
            LogicState::TwoState => "bit".to_owned(),
        },
        TypeData::BitVector {
            width,
            width_value,
            signed,
            state,
        } => emit_integral_vector_type(
            *state,
            *signed,
            &format!("[{}:0]", width_limit(file, *width, *width_value)),
        ),
        TypeData::Extern { package, name } => match package {
            Some(package) => format!(
                "{}::{}",
                emit_identifier(file, package),
                emit_identifier(file, name)
            ),
            // Unqualified type text can also be a built-in spelling such as
            // `string`.
            None => name.clone(),
        },
        TypeData::Integer { signed, kind } => match kind {
            IntegerTypeKind::Integer | IntegerTypeKind::Int => {
                if *signed {
                    String::new()
                } else {
                    "unsigned".to_owned()
                }
            }
            IntegerTypeKind::Time if *signed => "time signed".to_owned(),
            IntegerTypeKind::Time => "time".to_owned(),
            _ if *signed => kind.keyword().to_owned(),
            _ => format!("{} unsigned", kind.keyword()),
        },
        TypeData::PackedArray { .. } => emit_packed_array_type(file, data_type),
        TypeData::UnpackedArray { element, .. } => emit_type(file, *element),
    }
}

/// Emits a two-state bit or four-state logic vector's type fragment and
/// dimensions.
fn emit_integral_vector_type(state: LogicState, signed: bool, dimensions: &str) -> String {
    match (state, signed) {
        (LogicState::TwoState, true) => format!("bit signed {dimensions}"),
        (LogicState::TwoState, false) => format!("bit {dimensions}"),
        (LogicState::FourState, true) => format!("signed {dimensions}"),
        (LogicState::FourState, false) => dimensions.to_owned(),
    }
}

/// Emits consecutive packed-array dimensions from the outermost wrapper inward.
fn emit_packed_array_type(file: &VastFile, data_type: VastDataType) -> String {
    let mut dimension_text = String::new();
    let mut element = data_type;
    while let TypeData::PackedArray {
        element: nested_element,
        dimensions,
    } = &file.ast.data_types[element.0.index]
    {
        dimension_text.push_str(&packed_dimensions(dimensions));
        element = *nested_element;
    }

    match &file.ast.data_types[element.0.index] {
        TypeData::BitVector {
            width,
            width_value,
            signed,
            state,
        } => emit_integral_vector_type(
            *state,
            *signed,
            &format!(
                "{dimension_text}[{}:0]",
                width_limit(file, *width, *width_value)
            ),
        ),
        _ => {
            let element_type = emit_type(file, element);
            if element_type.is_empty() {
                dimension_text
            } else {
                format!("{element_type} {dimension_text}")
            }
        }
    }
}

/// Emits a type around its identifier, placing unpacked dimensions afterwards.
fn emit_type_with_identifier(file: &VastFile, data_type: VastDataType, name: &str) -> String {
    let mut base_type = data_type;
    while let TypeData::UnpackedArray { element, .. } = &file.ast.data_types[base_type.0.index] {
        base_type = *element;
    }

    let rendered_type = emit_type(file, base_type);
    let mut result = if rendered_type.is_empty() {
        name.to_owned()
    } else {
        format!("{rendered_type} {name}")
    };

    let mut current_type = data_type;
    while let TypeData::UnpackedArray {
        element,
        dimensions,
    } = &file.ast.data_types[current_type.0.index]
    {
        for dimension in dimensions {
            match file.file_type {
                VastFileType::SystemVerilog => {
                    write!(result, "[{dimension}]").expect("writing to String cannot fail");
                }
                VastFileType::Verilog => {
                    write!(result, "[0:{}]", dimension - 1).expect("writing to String cannot fail");
                }
            }
        }
        current_type = *element;
    }

    result
}

/// Emits an import declaration at file, module header, or module body scope.
fn emit_package_import(import: &PackageImport) -> String {
    format!("import {}::{};", import.package, import.item)
}

/// Emits a module header and its ordered module members.
fn emit_module(file: &VastFile, module: &ModuleData) -> String {
    let mut result = format!("module {}", emit_identifier(file, &module.name));
    for import in &module.imports {
        result.push(' ');
        result.push_str(&emit_package_import(import));
    }
    if !module.parameter_ports.is_empty() {
        result.push_str(" #(\n");
        for (index, parameter) in module.parameter_ports.iter().enumerate() {
            if index != 0 {
                result.push_str(",\n");
            }
            write!(result, "  {} ", parameter_keyword(parameter.kind))
                .expect("writing to String cannot fail");
            match &parameter.declaration {
                ParameterPortDeclaration::Value { data_type, default } => {
                    if let Some(data_type) = data_type {
                        result.push_str(&emit_declaration_without_semicolon(
                            file,
                            parameter_data_kind(file, *data_type),
                            *data_type,
                            &parameter.name,
                        ));
                    } else {
                        result.push_str(&parameter.name);
                    }
                    if let Some(default) = default {
                        write!(result, " = {}", emit_expr(file, *default))
                            .expect("writing to String cannot fail");
                    }
                }
                ParameterPortDeclaration::Type { default } => {
                    write!(result, "type {}", parameter.name)
                        .expect("writing to String cannot fail");
                    if let Some(default) = default {
                        write!(result, " = {}", emit_complete_type(file, *default))
                            .expect("writing to String cannot fail");
                    }
                }
            }
        }
        result.push_str("\n)");
        if !module.ports.is_empty() {
            result.push(' ');
        }
    }

    let needs_explicit_port_list = !module.imports.is_empty() && module.parameter_ports.is_empty();
    if needs_explicit_port_list {
        result.push(' ');
    }

    if module.ports.is_empty() {
        if needs_explicit_port_list {
            result.push_str("()");
        }
        result.push_str(";\n");
    } else {
        result.push_str("(\n");
        for (index, handle) in module.ports.iter().enumerate() {
            if index != 0 {
                result.push_str(",\n");
            }
            let port = &file.ast.ports[handle.0.index];
            let direction = match port.direction {
                ModulePortDirection::Input => "input",
                ModulePortDirection::Output => "output",
                ModulePortDirection::InOut => "inout",
            };
            let kind = port_declaration_kind(file, port);
            write!(
                result,
                "  {direction} {}",
                emit_declaration_without_semicolon(file, kind, port.data_type, &port.name)
            )
            .expect("writing to String cannot fail");
        }
        result.push_str("\n);\n");
    }

    if module.members.is_empty() {
        result.push('\n');
    } else {
        for member in &module.members {
            result.push_str(&indent(&emit_member(file, member)));
            result.push('\n');
        }
    }
    result.push_str("endmodule");
    result
}

/// Determines the declaration keyword emitted for an ANSI port.
pub(crate) fn port_declaration_kind(file: &VastFile, port: &PortData) -> DataKind {
    if base_integer_kind(file, port.data_type) == Some(IntegerTypeKind::Int) {
        DataKind::Int
    } else if port.direction != ModulePortDirection::InOut
        && uses_complete_type(file, port.data_type)
        && !(port.kind == DataKind::Wire && is_time_type(file, port.data_type))
    {
        DataKind::User
    } else {
        port.kind
    }
}

/// Emits the complete spelling of a type, including its built-in base kind.
fn emit_complete_type(file: &VastFile, data_type: VastDataType) -> String {
    emit_declaration_without_semicolon(file, parameter_data_kind(file, data_type), data_type, "")
        .trim_end()
        .to_owned()
}

/// Returns the selected parameter declaration keyword.
fn parameter_keyword(kind: ParameterKind) -> &'static str {
    match kind {
        ParameterKind::Parameter => "parameter",
        ParameterKind::Localparam => "localparam",
    }
}

/// Chooses the complete declaration kind corresponding to a parameter type.
fn parameter_data_kind(file: &VastFile, data_type: VastDataType) -> DataKind {
    match &file.ast.data_types[data_type.0.index] {
        TypeData::Scalar {
            state: LogicState::FourState,
            ..
        }
        | TypeData::BitVector {
            state: LogicState::FourState,
            ..
        } => DataKind::Logic,
        TypeData::Scalar {
            state: LogicState::TwoState,
            ..
        }
        | TypeData::BitVector {
            state: LogicState::TwoState,
            ..
        }
        | TypeData::Extern { .. }
        | TypeData::String => DataKind::User,
        TypeData::Integer { kind, .. } => match kind {
            IntegerTypeKind::Integer => DataKind::Integer,
            IntegerTypeKind::Int => DataKind::Int,
            _ => DataKind::User,
        },
        TypeData::PackedArray { element, .. } | TypeData::UnpackedArray { element, .. } => {
            parameter_data_kind(file, *element)
        }
    }
}

/// Emits one module member without the containing module's indentation.
fn emit_member(file: &VastFile, member: &MemberData) -> String {
    match member {
        MemberData::TimeUnit(value) => format!(
            "timeunit {}{};",
            value.magnitude.value(),
            value.unit.suffix()
        ),
        MemberData::TimePrecision(value) => format!(
            "timeprecision {}{};",
            value.magnitude.value(),
            value.unit.suffix()
        ),
        MemberData::Declaration {
            kind,
            name,
            data_type,
        } => format!(
            "{};",
            emit_declaration_without_semicolon(file, *kind, *data_type, name)
        ),
        MemberData::ContinuousAssignment { lhs, rhs } => {
            format!(
                "assign {} = {};",
                emit_expr(file, *lhs),
                emit_expr(file, *rhs)
            )
        }
        MemberData::Tran {
            name,
            width,
            left,
            right,
        } => {
            let range = if *width == 1 {
                String::new()
            } else {
                format!("[{}:0]", width - 1)
            };
            format!(
                "tran {name}{range}({}, {});",
                emit_expr(file, *left),
                emit_expr(file, *right)
            )
        }
        MemberData::Instantiation(handle) => emit_instantiation(file, *handle),
        MemberData::Import(import) => emit_package_import(import),
        MemberData::Function(handle) => emit_function(file, *handle),
        MemberData::Always(handle) => emit_always(file, *handle),
        MemberData::Generate(handle) => emit_generate(file, *handle),
        MemberData::Parameter {
            local,
            def,
            name,
            rhs,
            int_kind,
        } => {
            let keyword = if *local { "localparam" } else { "parameter" };
            let name = emit_identifier(file, name);
            let declaration = if let Some(definition) = def {
                let definition = &file.ast.defs[definition.0.index];
                emit_declaration_without_semicolon(
                    file,
                    definition.kind,
                    definition.data_type,
                    &name,
                )
            } else if *int_kind {
                format!("int {name}")
            } else {
                name
            };
            format!("{keyword} {declaration} = {};", emit_expr(file, *rhs))
        }
        MemberData::TypeParameter {
            kind,
            name,
            default,
        } => format!(
            "{} type {name} = {};",
            parameter_keyword(*kind),
            emit_complete_type(file, *default)
        ),
        MemberData::Conditional(handle) => emit_conditional(file, *handle),
        MemberData::Comment(text) => emit_comment(text),
        MemberData::BlankLine => String::new(),
        MemberData::Inline(text) => text.clone(),
        MemberData::Macro { expr, semicolon } => {
            let suffix = if *semicolon { ";" } else { "" };
            format!("{}{suffix}", emit_expr(file, *expr))
        }
    }
}

/// Emits an automatic function with typed arguments and ordered local state.
fn emit_function(file: &VastFile, handle: VastFunction) -> String {
    let function = &file.ast.functions[handle.0.index];
    let result = function_result_declaration(file, function);
    let arguments = function
        .inputs
        .iter()
        .map(|input| {
            let kind = if uses_complete_type(file, input.data_type) {
                DataKind::User
            } else {
                input.kind
            };
            format!(
                "input {}",
                emit_declaration_without_semicolon(file, kind, input.data_type, &input.name)
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    let mut output = format!("function automatic {result} ({arguments});");
    for local in &function.locals {
        output.push('\n');
        output.push_str(&indent(&format!(
            "{};",
            emit_declaration_without_semicolon(file, local.kind, local.data_type, &local.name)
        )));
    }
    output.push('\n');
    let body = &file.ast.blocks[function.body.0.index];
    if let [StatementData::Case(case)] = body.statements.as_slice()
        && file.ast.cases[case.0.index].wildcard_z
    {
        output.push_str(&indent(&emit_case(file, *case)));
    } else {
        output.push_str(&indent(&emit_statement_block(file, function.body)));
    }
    output.push_str("\nendfunction");
    output
}

/// Formats a function result with an explicit SystemVerilog storage type.
fn function_result_declaration(file: &VastFile, function: &FunctionData) -> String {
    match &file.ast.data_types[function.result_type.0.index] {
        TypeData::Integer { .. } => {
            let declaration_kind = parameter_data_kind(file, function.result_type);
            emit_declaration_without_semicolon(
                file,
                declaration_kind,
                function.result_type,
                &function.name,
            )
        }
        _ if file.file_type == VastFileType::SystemVerilog
            && !uses_complete_type(file, function.result_type) =>
        {
            emit_declaration_without_semicolon(
                file,
                DataKind::Logic,
                function.result_type,
                &function.name,
            )
        }
        _ => emit_type_with_identifier(file, function.result_type, &function.name),
    }
}

/// Combines declaration kind and type without introducing unnecessary spaces.
fn emit_declaration_without_semicolon(
    file: &VastFile,
    kind: DataKind,
    data_type: VastDataType,
    name: &str,
) -> String {
    if let Some(atom) = base_integer_kind(file, data_type) {
        let atom_kind = match atom {
            IntegerTypeKind::Integer => Some(DataKind::Integer),
            IntegerTypeKind::Int => Some(DataKind::Int),
            _ => None,
        };
        if let Some(atom_kind) = atom_kind {
            if kind == DataKind::Wire && atom == IntegerTypeKind::Integer {
                return format!(
                    "wire {}",
                    emit_declaration_without_semicolon(file, atom_kind, data_type, name)
                );
            }
            if matches!(kind, DataKind::Reg | DataKind::Logic) {
                return emit_declaration_without_semicolon(file, atom_kind, data_type, name);
            }
        }
    }
    let kind =
        if matches!(kind, DataKind::Reg | DataKind::Logic) && uses_complete_type(file, data_type) {
            DataKind::User
        } else {
            kind
        };
    let kind_spelling = match kind {
        DataKind::Reg => "reg",
        DataKind::Wire => "wire",
        DataKind::Logic => "logic",
        DataKind::Integer => "integer",
        DataKind::Int => "int",
        DataKind::Genvar => "genvar",
        DataKind::User | DataKind::UntypedEnum => "",
    };
    let type_and_name = emit_type_with_identifier(file, data_type, name);
    if kind_spelling.is_empty() {
        type_and_name
    } else {
        format!("{kind_spelling} {type_and_name}")
    }
}

/// Emits a nested generate loop and all of its ordered module members.
fn emit_generate(file: &VastFile, handle: GenerateLoop) -> String {
    let generate = &file.ast.generates[handle.0.index];
    let label = generate.label.as_ref().map_or_else(String::new, |name| {
        // The following newline terminates an escaped block label.
        format!(" : {}", emit_identifier(file, name).trim_end())
    });
    let name = emit_identifier(file, &generate.name);
    let mut result = format!(
        "for (genvar {name} = {}; {name} < {}; {name} = {name} + 1) begin{label}",
        emit_expr(file, generate.start),
        emit_expr(file, generate.end),
    );
    for member in &generate.members {
        result.push('\n');
        result.push_str(&indent(&emit_member(file, member)));
    }
    result.push_str("\nend");
    result
}

/// Emits an always, always_ff, or always_comb procedural block.
fn emit_always(file: &VastFile, handle: VastAlwaysBase) -> String {
    let block = &file.ast.always[handle.0.index];
    match block.kind {
        AlwaysKind::AlwaysComb => {
            format!("always_comb {}", emit_statement_block(file, block.block))
        }
        AlwaysKind::AlwaysFF | AlwaysKind::AlwaysAt => {
            let keyword = match block.kind {
                AlwaysKind::AlwaysFF => "always_ff",
                AlwaysKind::AlwaysAt => "always",
                AlwaysKind::AlwaysComb => unreachable!("always_comb has a dedicated emission"),
            };
            let sensitivity_list = block
                .sensitivity_list
                .iter()
                .map(|expr| emit_expr(file, *expr))
                .collect::<Vec<_>>()
                .join(" or ");
            format!(
                "{keyword} @ ({sensitivity_list}) {}",
                emit_statement_block(file, block.block)
            )
        }
    }
}

/// Emits a begin/end-delimited sequence of procedural statements.
fn emit_statement_block(file: &VastFile, handle: VastStatementBlock) -> String {
    let block = &file.ast.blocks[handle.0.index];
    if block.statements.is_empty() {
        return "begin end".to_owned();
    }
    let mut result = "begin\n".to_owned();
    for statement in &block.statements {
        result.push_str(&indent(&emit_statement(file, statement)));
        result.push('\n');
    }
    result.push_str("end");
    result
}

/// Emits one statement without its containing begin/end block's indentation.
fn emit_statement(file: &VastFile, statement: &StatementData) -> String {
    match statement {
        StatementData::BlockingAssignment { lhs, rhs } => {
            format!("{} = {};", emit_expr(file, *lhs), emit_expr(file, *rhs))
        }
        StatementData::NonblockingAssignment { lhs, rhs } => {
            format!("{} <= {};", emit_expr(file, *lhs), emit_expr(file, *rhs))
        }
        StatementData::ContinuousAssignment { lhs, rhs } => {
            format!(
                "assign {} = {};",
                emit_expr(file, *lhs),
                emit_expr(file, *rhs)
            )
        }
        StatementData::Conditional(handle) => emit_conditional(file, *handle),
        StatementData::Case(handle) => emit_case(file, *handle),
        StatementData::Comment(text) => emit_comment(text),
        StatementData::BlankLine => String::new(),
        StatementData::Inline(text) => text.clone(),
    }
}

/// Emits an if statement and its optional else-if and else clauses.
fn emit_conditional(file: &VastFile, handle: Conditional) -> String {
    let conditional = &file.ast.conditionals[handle.0.index];
    let mut result = format!(
        "if ({}) {}",
        emit_expr(file, conditional.condition),
        emit_statement_block(file, conditional.consequent)
    );
    for (condition, block) in &conditional.alternates {
        result.push_str(" else ");
        if let Some(condition) = condition {
            write!(result, "if ({}) ", emit_expr(file, *condition))
                .expect("writing to String cannot fail");
        }
        result.push_str(&emit_statement_block(file, *block));
    }
    result
}

/// Emits an ordinary or wildcard case statement and its case/default arms.
fn emit_case(file: &VastFile, handle: CaseStatement) -> String {
    let case = &file.ast.cases[handle.0.index];
    let keyword = if case.wildcard_z { "casez" } else { "case" };
    let qualifier = if case.unique { "unique " } else { "" };
    let mut result = format!("{qualifier}{keyword} ({})", emit_expr(file, case.selector));
    for (pattern, block) in &case.arms {
        let label = pattern.map_or_else(|| "default".to_owned(), |expr| emit_expr(file, expr));
        let statements = &file.ast.blocks[block.0.index].statements;
        let body = match statements.as_slice() {
            [
                statement @ (StatementData::BlockingAssignment { .. }
                | StatementData::NonblockingAssignment { .. }),
            ] if case.wildcard_z => emit_statement(file, statement),
            _ => emit_statement_block(file, *block),
        };
        result.push('\n');
        result.push_str(&indent(&format!("{label}: {body}")));
    }
    result.push_str("\nendcase");
    result
}

/// Emits an instantiation, including multiline named parameters and ports.
fn emit_instantiation(file: &VastFile, handle: Instantiation) -> String {
    let instantiation = &file.ast.instantiations[handle.0.index];
    let mut result = format!("{} ", emit_identifier(file, &instantiation.module_name));
    if !instantiation.parameters.is_empty() {
        result.push_str("#(\n");
        for (index, (name, expr)) in instantiation.parameters.iter().enumerate() {
            if index != 0 {
                result.push_str(",\n");
            }
            write!(result, "  .{name}({})", emit_argument(file, *expr))
                .expect("writing to String cannot fail");
        }
        result.push_str("\n) ");
    }
    writeln!(result, "{} (", instantiation.instance_name).expect("writing to String cannot fail");
    for (index, (name, expr)) in instantiation.ports.iter().enumerate() {
        if index != 0 {
            result.push_str(",\n");
        }
        let value = expr.map_or_else(String::new, |expr| emit_expr(file, expr));
        write!(result, "  .{name}({value})").expect("writing to String cannot fail");
    }
    result.push_str("\n);");
    result
}

/// Prefixes every nonempty line with two spaces while preserving blank lines.
fn indent(text: &str) -> String {
    text.split('\n')
        .map(|line| {
            if line.is_empty() {
                String::new()
            } else {
                format!("  {line}")
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Emits every line of a comment with the corresponding Verilog prefix.
fn emit_comment(text: &str) -> String {
    text.split('\n')
        .map(|line| {
            if line.is_empty() {
                "//".to_owned()
            } else {
                format!("// {line}")
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Emits an argument according to whether it denotes a value or type.
fn emit_argument(file: &VastFile, argument: SvArgument) -> String {
    match argument {
        SvArgument::Value(value) => emit_expr(file, value),
        SvArgument::Type(data_type) => emit_complete_type(file, data_type),
    }
}

/// Joins mixed arguments with the same comma spacing as ordinary expressions.
fn join_arguments(file: &VastFile, arguments: &[SvArgument]) -> String {
    arguments
        .iter()
        .map(|argument| emit_argument(file, *argument))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Joins expressions with the comma spacing used by the C++ VAST emitter.
fn join_expressions(file: &VastFile, expressions: &[Expr]) -> String {
    expressions
        .iter()
        .map(|expr| emit_expr(file, *expr))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Emits a chain of selects and reports whether its base is a scalar.
/// A select is unsigned even when its subject is signed. A one-element
/// concatenation preserves this property and is valid on either side of an
/// assignment. Collapse repeated scalar selects together to avoid indexing
/// the concatenation itself.
fn emit_select(file: &VastFile, expr: Expr, text: &mut String) -> bool {
    match &file.ast.expressions[expr.0.index] {
        ExprData::Index { subject, index } => {
            let scalar = emit_select(file, *subject, text);
            if scalar {
                assert!(
                    literal_value(file, *index) == Some(0),
                    "a scalar signal can only be indexed with zero"
                );
            } else {
                write!(text, "[{}]", emit_expr(file, *index))
                    .expect("writing to String cannot fail");
            }
            scalar
        }
        ExprData::Slice { subject, hi, lo } => {
            let scalar = emit_select(file, *subject, text);
            if scalar {
                assert!(
                    literal_value(file, *hi) == Some(0) && literal_value(file, *lo) == Some(0),
                    "a scalar signal can only be sliced at [0:0]"
                );
            } else {
                write!(text, "[{}:{}]", emit_expr(file, *hi), emit_expr(file, *lo))
                    .expect("writing to String cannot fail");
            }
            scalar
        }
        ExprData::IndexedPartSelect {
            subject,
            start,
            width,
        } => {
            let scalar = emit_select(file, *subject, text);
            if scalar {
                assert!(
                    literal_value(file, *start) == Some(0) && *width == 1,
                    "a scalar signal can only be selected at [0 +: 1]"
                );
            } else {
                write!(text, "[{} +: {width}]", emit_expr(file, *start))
                    .expect("writing to String cannot fail");
            }
            scalar
        }
        ExprData::Name {
            name,
            data_type: Some(ty),
        } if matches!(file.ast.data_types[ty.0.index], TypeData::Scalar { .. }) => {
            let name = emit_identifier(file, name);
            if file.type_is_signed(*ty) {
                write!(text, "{{{name}}}").expect("writing to String cannot fail");
            } else {
                text.push_str(&name);
            }
            true
        }
        _ => {
            text.push_str(&parenthesize_if(
                emit_expr(file, expr),
                precedence(file, expr) < 13,
            ));
            false
        }
    }
}

/// Returns the small integer value of a literal when it is available.
fn literal_value(file: &VastFile, expression: Expr) -> Option<i64> {
    match &file.ast.expressions[expression.0.index] {
        ExprData::Literal {
            value: LiteralValue::Nonnegative(n),
            ..
        } => Some(*n),
        _ => None,
    }
}

/// Emits literal widths folded by one and symbolic widths as subtraction.
fn width_limit(file: &VastFile, width: Expr, value: Option<i64>) -> String {
    match value.or_else(|| literal_value(file, width)) {
        Some(value) => (value - 1).to_string(),
        None => {
            let rendered = emit_expr(file, width);
            let rendered = parenthesize_if(rendered, precedence(file, width) < 9);
            format!("{rendered} - 1")
        }
    }
}

/// Emits all packed-array dimensions consecutively and without spaces.
fn packed_dimensions(dimensions: &[i64]) -> String {
    let mut result = String::new();
    for dimension in dimensions {
        write!(result, "[{}:0]", dimension - 1).expect("writing to String cannot fail");
    }
    result
}

/// Returns the built-in integer atom behind any unpacked array dimensions.
fn base_integer_kind(file: &VastFile, data_type: VastDataType) -> Option<IntegerTypeKind> {
    match &file.ast.data_types[data_type.0.index] {
        TypeData::Integer { kind, .. } => Some(*kind),
        TypeData::UnpackedArray { element, .. } => base_integer_kind(file, *element),
        _ => None,
    }
}

/// Reports whether this type already includes its complete type keyword or
/// name.
fn uses_complete_type(file: &VastFile, data_type: VastDataType) -> bool {
    match &file.ast.data_types[data_type.0.index] {
        TypeData::Scalar {
            state: LogicState::TwoState,
            ..
        }
        | TypeData::BitVector {
            state: LogicState::TwoState,
            ..
        }
        | TypeData::Extern { .. }
        | TypeData::String => true,
        TypeData::Integer { kind, .. } => {
            !matches!(kind, IntegerTypeKind::Integer | IntegerTypeKind::Int)
        }
        TypeData::PackedArray { element, .. } | TypeData::UnpackedArray { element, .. } => {
            uses_complete_type(file, *element)
        }
        _ => false,
    }
}

/// Reports whether a declared type is an integral four-state `time` atom.
fn is_time_type(file: &VastFile, data_type: VastDataType) -> bool {
    match &file.ast.data_types[data_type.0.index] {
        TypeData::Integer {
            kind: IntegerTypeKind::Time,
            ..
        } => true,
        TypeData::UnpackedArray { element, .. } => is_time_type(file, *element),
        _ => false,
    }
}

/// Returns Verilog operator precedence, using 13 for atomic expressions.
fn precedence(file: &VastFile, expr: Expr) -> i8 {
    match &file.ast.expressions[expr.0.index] {
        ExprData::Unary { .. } => 12,
        ExprData::Binary { op, .. } => binary_precedence(*op),
        ExprData::Ternary { .. } => 0,
        // Inline source may contain any Verilog operator.
        ExprData::InlineVerilog { .. } => -1,
        _ => 13,
    }
}

/// Returns the precedence associated with one binary operator.
fn binary_precedence(op: BinaryOp) -> i8 {
    match op {
        BinaryOp::Power => 11,
        BinaryOp::Mul | BinaryOp::Div | BinaryOp::Mod => 10,
        BinaryOp::Add | BinaryOp::Sub => 9,
        BinaryOp::Shll | BinaryOp::Shra | BinaryOp::Shrl => 8,
        BinaryOp::Ge | BinaryOp::Gt | BinaryOp::Le | BinaryOp::Lt => 7,
        BinaryOp::Ne
        | BinaryOp::CaseNe
        | BinaryOp::Eq
        | BinaryOp::CaseEq
        | BinaryOp::NeX
        | BinaryOp::EqX => 6,
        BinaryOp::BitwiseAnd => 5,
        BinaryOp::BitwiseXor => 4,
        BinaryOp::BitwiseOr => 3,
        BinaryOp::LogicalAnd => 2,
        BinaryOp::LogicalOr => 1,
    }
}

/// Returns the source spelling of one unary operator.
fn unary_spelling(op: UnaryOp) -> &'static str {
    match op {
        UnaryOp::Negate => "-",
        UnaryOp::BitwiseNot => "~",
        UnaryOp::LogicalNot => "!",
        UnaryOp::AndReduce => "&",
        UnaryOp::OrReduce => "|",
        UnaryOp::XorReduce => "^",
    }
}

/// Returns the source spelling of one binary operator.
fn binary_spelling(op: BinaryOp) -> &'static str {
    match op {
        BinaryOp::Add => "+",
        BinaryOp::Sub => "-",
        BinaryOp::Mul => "*",
        BinaryOp::Div => "/",
        BinaryOp::Mod => "%",
        BinaryOp::Power => "**",
        BinaryOp::BitwiseAnd => "&",
        BinaryOp::BitwiseOr => "|",
        BinaryOp::BitwiseXor => "^",
        BinaryOp::Shll => "<<",
        BinaryOp::Shra => ">>>",
        BinaryOp::Shrl => ">>",
        BinaryOp::Ne => "!=",
        BinaryOp::CaseNe | BinaryOp::NeX => "!==",
        BinaryOp::Eq => "==",
        BinaryOp::CaseEq | BinaryOp::EqX => "===",
        BinaryOp::Ge => ">=",
        BinaryOp::Gt => ">",
        BinaryOp::Le => "<=",
        BinaryOp::Lt => "<",
        BinaryOp::LogicalAnd => "&&",
        BinaryOp::LogicalOr => "||",
    }
}

/// Detects reductions, which must be parenthesized within binary expressions.
fn is_reduction(file: &VastFile, expr: Expr) -> bool {
    matches!(
        file.ast.expressions[expr.0.index],
        ExprData::Unary {
            op: UnaryOp::AndReduce | UnaryOp::OrReduce | UnaryOp::XorReduce,
            ..
        }
    )
}

/// Adds parentheses only when required by Verilog's precedence rules.
fn parenthesize_if(text: String, condition: bool) -> String {
    if condition { format!("({text})") } else { text }
}

/// Detects width-cast expressions that do not need cosmetic parentheses.
fn is_digits_or_identifier(text: &str) -> bool {
    if text.is_empty() {
        return false;
    }
    if text.bytes().all(|byte| byte.is_ascii_digit()) {
        return true;
    }
    let mut bytes = text.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_')
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'$')
}

#[cfg(test)]
mod tests {
    use crate::{
        Expr, LiteralFormat, ModulePortDirection, ParameterKind, VastFile, VastFileType, VastModule,
    };

    /// Confirms that all lightweight AST references are independently copyable.
    #[test]
    fn expression_and_module_handles_are_copyable() {
        fn assert_copy<T: Copy>() {}

        assert_copy::<Expr>();
        assert_copy::<VastModule>();
    }

    /// Rejects handles from another file instead of silently indexing its
    /// arena.
    #[test]
    #[should_panic(expected = "VAST handle belongs to a different file")]
    fn cross_file_type_handles_are_rejected() {
        let mut first = VastFile::new(VastFileType::Verilog);
        let mut second = VastFile::new(VastFileType::Verilog);
        let module = first.add_module("first");
        let foreign_type = second.make_scalar_type();

        first.add_input(module, "bad", &foreign_type).unwrap();
    }

    /// Rejects foreign expressions even when they are nested inside a builder.
    #[test]
    #[should_panic(expected = "VAST handle belongs to a different file")]
    fn cross_file_compound_expressions_are_rejected() {
        let mut first = VastFile::new(VastFileType::Verilog);
        let mut second = VastFile::new(VastFileType::Verilog);
        let local = first.make_unsized_decimal_literal(1);
        let foreign = second.make_unsized_decimal_literal(2);

        first.make_concat(&[&local, &foreign]);
    }

    /// Reports duplicate declarations with the existing stable C++ error text.
    #[test]
    fn duplicate_registers_and_logic_return_deterministic_errors() {
        let mut file = VastFile::new(VastFileType::SystemVerilog);
        let module = file.add_module("duplicates");
        let scalar = file.make_scalar_type();
        file.add_input(module, "z", &scalar).unwrap();
        file.add_wire(module, "a", &scalar).unwrap();
        file.add_wire(module, "middle", &scalar).unwrap();

        let register_error = file
            .add_reg(module, "a", &scalar)
            .expect_err("register may not reuse an existing wire name");
        assert_eq!(
            register_error.to_string(),
            "FAILED_PRECONDITION: Attempted to declare reg with name 'a' multiple times \
             in the same module. Already defined: [a, middle, z]"
        );

        let logic_error = file
            .add_logic(module, "z", &scalar)
            .expect_err("logic may not reuse an existing port name");
        assert_eq!(
            logic_error.to_string(),
            "FAILED_PRECONDITION: Attempted to declare logic with name 'z' multiple times \
             in the same module. Already defined: [a, middle, z]"
        );
    }

    /// Reports duplicate port declarations without mutating the module.
    #[test]
    fn duplicate_ports_return_an_error() {
        let mut file = VastFile::new(VastFileType::Verilog);
        let module = file.add_module("duplicate_port");
        let scalar = file.make_scalar_type();
        file.add_input(module, "signal", &scalar).unwrap();
        let error = file.add_output(module, "signal", &scalar).unwrap_err();
        assert_eq!(
            error.to_string(),
            "FAILED_PRECONDITION: Attempted to declare output with name 'signal' multiple times in the same module. Already defined: [signal]"
        );
    }

    /// Reports duplicate wire declarations through the fallible wire API.
    #[test]
    fn duplicate_wires_return_an_error() {
        let mut file = VastFile::new(VastFileType::Verilog);
        let module = file.add_module("duplicate_wire");
        let scalar = file.make_scalar_type();
        file.add_wire(module, "signal", &scalar).unwrap();
        let error = file
            .add_wire(module, "signal", &scalar)
            .expect_err("duplicate wire names are rejected");
        assert_eq!(
            error.to_string(),
            "FAILED_PRECONDITION: Attempted to declare wire with name 'signal' multiple times \
             in the same module. Already defined: [signal]"
        );
    }

    /// Rejects duplicate parameters before emitting an invalid declaration.
    #[test]
    fn duplicate_parameters_return_an_error() {
        let mut file = VastFile::new(VastFileType::Verilog);
        let module = file.add_module("parameters");
        let value = file.make_unsized_decimal_literal(1);
        file.add_parameter(module, "P", &value).unwrap();
        let error = file.add_parameter(module, "P", &value).unwrap_err();
        assert_eq!(
            error.to_string(),
            "FAILED_PRECONDITION: Attempted to declare parameter with name 'P' multiple times in the same module. Already defined: [P]"
        );
        assert_eq!(
            file.emit(),
            "module parameters;\n  parameter P = 1;\nendmodule\n"
        );
    }

    /// Keeps all three port directions available through file-owned inspection.
    #[test]
    fn inout_ports_are_introspectable_and_emit_correctly() {
        let mut file = VastFile::new(VastFileType::Verilog);
        let module = file.add_module("tristate");
        let scalar = file.make_scalar_type();
        file.add_inout(module, "bus", &scalar).unwrap();

        let ports = file.module_ports(module);
        assert_eq!(ports.len(), 1);
        assert_eq!(file.port_direction(ports[0]), ModulePortDirection::InOut);
        assert_eq!(file.port_name(ports[0]), "bus");
        assert_eq!(
            file.emit(),
            "module tristate(\n  inout wire bus\n);\n\nendmodule\n"
        );
    }

    #[test]
    fn inline_verilog_expression_preserves_text_and_precedence() {
        let mut file = VastFile::new(VastFileType::SystemVerilog);
        let value = file.make_inline_verilog_expression("defaults::WIDTH + 1");
        assert_eq!(file.emit_expression(&value), "defaults::WIDTH + 1");

        let scale = file.make_unsized_decimal_literal(4);
        let product = file.make_mul(&scale, &value);
        assert_eq!(file.emit_expression(&product), "4 * (defaults::WIDTH + 1)");
    }

    /// Preserves asymmetric associativity and mandatory reduction parentheses.
    #[test]
    fn expression_precedence_matches_cpp_vast() {
        let mut file = VastFile::new(VastFileType::Verilog);
        let module = file.add_module("precedence");
        let scalar = file.make_scalar_type();
        let a = file.add_input(module, "a", &scalar).unwrap().to_expr();
        let b = file.add_input(module, "b", &scalar).unwrap().to_expr();
        let c = file.add_input(module, "c", &scalar).unwrap().to_expr();

        let sum = file.make_add(&a, &b);
        let product = file.make_mul(&sum, &c);
        assert_eq!(file.emit_expression(&product), "(a + b) * c");

        let right_difference = file.make_sub(&b, &c);
        let difference = file.make_sub(&a, &right_difference);
        assert_eq!(file.emit_expression(&difference), "a - (b - c)");

        let reduced_a = file.make_or_reduce(&a);
        let reduced_b = file.make_and_reduce(&b);
        let reductions = file.make_logical_or(&reduced_a, &reduced_b);
        assert_eq!(file.emit_expression(&reductions), "(|a) || (&b)");

        let negated = file.make_logical_not(&a);
        let nested_unary = file.make_bitwise_not(&negated);
        assert_eq!(file.emit_expression(&nested_unary), "~(!a)");

        let inner_ternary = file.make_ternary(&a, &b, &c);
        let outer_ternary = file.make_ternary(&inner_ternary, &b, &c);
        assert_eq!(file.emit_expression(&outer_ternary), "(a ? b : c) ? b : c");
    }

    /// Preserves IEEE Verilog's left-associative exponentiation semantics.
    #[test]
    fn exponentiation_associates_left_and_preserves_explicit_right_nesting() {
        let mut file = VastFile::new(VastFileType::SystemVerilog);
        let module = file.add_module("exponentiation");
        let scalar = file.make_scalar_type();
        let a = file.add_input(module, "a", &scalar).unwrap().to_expr();
        let b = file.add_input(module, "b", &scalar).unwrap().to_expr();
        let c = file.add_input(module, "c", &scalar).unwrap().to_expr();
        let d = file.add_input(module, "d", &scalar).unwrap().to_expr();

        let a_to_b = file.make_power(&a, &b);
        let left_nested = file.make_power(&a_to_b, &c);
        assert_eq!(file.emit_expression(&left_nested), "a ** b ** c");

        let b_to_c = file.make_power(&b, &c);
        let right_nested = file.make_power(&a, &b_to_c);
        assert_eq!(file.emit_expression(&right_nested), "a ** (b ** c)");

        let left_chain = file.make_power(&left_nested, &d);
        assert_eq!(file.emit_expression(&left_chain), "a ** b ** c ** d");

        let c_to_d = file.make_power(&c, &d);
        let b_to_c_to_d = file.make_power(&b, &c_to_d);
        let right_chain = file.make_power(&a, &b_to_c_to_d);
        assert_eq!(file.emit_expression(&right_chain), "a ** (b ** (c ** d))");

        let balanced = file.make_power(&a_to_b, &c_to_d);
        assert_eq!(file.emit_expression(&balanced), "a ** b ** (c ** d)");

        let multiplied = file.make_mul(&b, &c);
        let mixed = file.make_power(&a, &multiplied);
        assert_eq!(file.emit_expression(&mixed), "a ** (b * c)");

        let reduced = file.make_or_reduce(&a);
        let reduction_base = file.make_power(&reduced, &b);
        assert_eq!(file.emit_expression(&reduction_base), "(|a) ** b");
    }

    /// Eliminates illegal bit-selects and part-selects of scalar signals.
    #[test]
    fn scalar_zero_indices_are_elided() {
        let mut file = VastFile::new(VastFileType::Verilog);
        let module = file.add_module("scalar");
        let scalar = file.make_scalar_type();
        let signal = file.add_input(module, "signal", &scalar).unwrap();

        let index = file.make_index(&signal.to_indexable_expr(), 0);
        let slice = file.make_slice(&signal.to_indexable_expr(), 0, 0);
        assert_eq!(file.emit_expression(&index.to_expr()), "signal");
        assert_eq!(file.emit_expression(&slice.to_expr()), "signal");
    }

    /// Preserves the signed keyword even when a one-bit vector becomes scalar.
    #[test]
    fn signed_single_bit_vectors_remain_signed_scalars() {
        let mut file = VastFile::new(VastFileType::Verilog);
        let module = file.add_module("signed_scalar");
        let scalar = file.make_bit_vector_type(1, true).unwrap();
        file.add_input(module, "value", &scalar).unwrap();

        assert!(file.type_is_signed(scalar));
        assert_eq!(
            file.emit(),
            "module signed_scalar(\n  input wire signed value\n);\n\nendmodule\n"
        );
    }

    /// Rejects constant zero widths before they can emit an invalid range.
    #[test]
    fn zero_expression_vector_widths_are_rejected() {
        let mut file = VastFile::new(VastFileType::SystemVerilog);
        let zero = file.make_unsized_decimal_literal(0);

        assert_eq!(
            file.make_bit_vector_type_expr(&zero, false)
                .unwrap_err()
                .to_string(),
            "bit-vector width must be greater than zero"
        );
    }

    /// Rejects negative expression widths with the direct-width error text.
    #[test]
    fn negative_expression_vector_widths_are_rejected() {
        let mut file = VastFile::new(VastFileType::SystemVerilog);
        let negative = file.make_unsized_decimal_literal(-1);

        assert_eq!(
            file.make_bit_vector_type_expr(&negative, true)
                .unwrap_err()
                .to_string(),
            "bit-vector width must be greater than zero"
        );
    }

    /// Keeps explicit one-bit expression vectors distinct from scalar types.
    #[test]
    fn one_bit_expression_vector_widths_preserve_their_explicit_range() {
        let mut file = VastFile::new(VastFileType::SystemVerilog);
        let module = file.add_module("one_bit_vector");
        let one = file.make_unsized_decimal_literal(1);
        let vector = file.make_bit_vector_type_expr(&one, false).unwrap();
        file.add_wire(module, "value", &vector).unwrap();

        assert_eq!(
            file.emit(),
            "module one_bit_vector;\n  wire [0:0] value;\nendmodule\n"
        );
    }

    /// Chooses integer, int, user, and logic parameter kinds from their type.
    #[test]
    fn typed_parameter_ports_preserve_their_complete_base_types() {
        let mut file = VastFile::new(VastFileType::SystemVerilog);
        let module = file.add_module("typed_parameters");
        let scalar = file.make_scalar_type();
        let signed_vector = file.make_bit_vector_type(8, true).unwrap();
        let signed_integer = file.make_integer_type(true);
        let unsigned_integer = file.make_integer_type(false);
        let signed_int = file.make_int_type(true);
        let unsigned_int = file.make_int_type(false);
        let external = file.make_extern_type("payload_t");
        let packaged = file.make_extern_package_type("bus_pkg", "word_t");
        let packed_external = file.make_packed_array_type(packaged, &[2]).unwrap();
        let value = file.make_unsized_decimal_literal(7);

        for (name, data_type) in [
            ("Scalar", scalar),
            ("Vector", signed_vector),
            ("Integer", signed_integer),
            ("UnsignedInteger", unsigned_integer),
            ("Int", signed_int),
            ("UnsignedInt", unsigned_int),
            ("External", external),
            ("PackedExternal", packed_external),
        ] {
            file.add_typed_parameter_port(module, name, &data_type, &value)
                .unwrap();
        }

        assert_eq!(
            file.emit(),
            r#"module typed_parameters #(
  parameter logic Scalar = 7,
  parameter logic signed [7:0] Vector = 7,
  parameter integer Integer = 7,
  parameter integer unsigned UnsignedInteger = 7,
  parameter int Int = 7,
  parameter int unsigned UnsignedInt = 7,
  parameter payload_t External = 7,
  parameter bus_pkg::word_t [1:0] PackedExternal = 7
);

endmodule
"#
        );
    }

    /// Preserves required, local, value, and type declarations in header order.
    #[test]
    fn parameter_ports_support_required_local_and_type_declarations() {
        let mut file = VastFile::new(VastFileType::SystemVerilog);
        let module = file.add_module("Params");
        let integer = file.make_int_type(true);
        let byte = file.make_bit_vector_type(8, false).unwrap();
        let four = file.make_unsized_decimal_literal(4);
        let width = file
            .add_value_parameter_port(module, "W", ParameterKind::Parameter, Some(&integer), None)
            .unwrap();
        let offset = file.make_add(&width.to_expr(), &four);
        file.add_value_parameter_port(
            module,
            "OFFSET",
            ParameterKind::Localparam,
            None,
            Some(&offset),
        )
        .unwrap();
        file.add_type_parameter_port(module, "Required", ParameterKind::Parameter, None)
            .unwrap();
        let word = file
            .add_type_parameter_port(module, "Word", ParameterKind::Parameter, Some(&byte))
            .unwrap();
        file.add_type_parameter_port(module, "Alias", ParameterKind::Localparam, Some(&word))
            .unwrap();
        file.add_type_parameter(module, "Body", ParameterKind::Parameter, &integer)
            .unwrap();
        file.add_type_parameter(module, "LocalBody", ParameterKind::Localparam, &word)
            .unwrap();

        assert_eq!(
            file.emit(),
            r#"module Params #(
  parameter int W,
  localparam OFFSET = W + 4,
  parameter type Required,
  parameter type Word = logic [7:0],
  localparam type Alias = Word
);
  parameter type Body = int;
  localparam type LocalBody = Word;
endmodule
"#
        );
    }

    /// Uses legal signing and width casts for every built-in scalar type.
    #[test]
    fn built_in_type_casts_preserve_width_and_signedness() {
        let mut file = VastFile::new(VastFileType::SystemVerilog);
        let module = file.add_module("casts");
        let byte = file.make_bit_vector_type(8, false).unwrap();
        let value = file.add_input(module, "value", &byte).unwrap().to_expr();
        let scalar = file.make_scalar_type();
        let signed_scalar = file.make_bit_vector_type(1, true).unwrap();
        let signed_byte = file.make_bit_vector_type(8, true).unwrap();
        let integer = file.make_integer_type(true);
        let unsigned_integer = file.make_integer_type(false);
        let int = file.make_int_type(true);
        let unsigned_int = file.make_int_type(false);
        let external = file.make_extern_package_type("bus_pkg", "payload_t");

        for (data_type, expected) in [
            (scalar, "logic'(value)"),
            (signed_scalar, "signed'(logic'(value))"),
            (byte, "unsigned'(type(logic [7:0])'(value))"),
            (signed_byte, "signed'(type(logic signed [7:0])'(value))"),
            (integer, "integer'(value)"),
            (unsigned_integer, "unsigned'(integer'(value))"),
            (int, "int'(value)"),
            (unsigned_int, "unsigned'(int'(value))"),
            (external, "bus_pkg::payload_t'(value)"),
        ] {
            let cast = file.make_type_cast(&data_type, &value).unwrap();
            assert_eq!(file.emit_expression(&cast), expected);
        }

        let default_width = file.make_unsized_decimal_literal(8);
        let width = file
            .add_parameter_port(module, "WIDTH", &default_width)
            .unwrap()
            .to_expr();
        let symbolic = file.make_bit_vector_type_expr(&width, true).unwrap();
        let cast = file.make_type_cast(&symbolic, &value).unwrap();
        assert_eq!(
            file.emit_expression(&cast),
            "signed'(type(logic signed [WIDTH - 1:0])'(value))"
        );

        let one = file.make_unsized_decimal_literal(1);
        let incremented_width = file.make_add(&width, &one);
        let compound = file
            .make_bit_vector_type_expr(&incremented_width, false)
            .unwrap();
        let compound_cast = file.make_type_cast(&compound, &value).unwrap();
        assert_eq!(
            file.emit_expression(&compound_cast),
            "unsigned'(type(logic [WIDTH + 1 - 1:0])'(value))"
        );
    }

    /// Formats arbitrary-width values without truncating them to machine words.
    #[test]
    fn wide_literals_preserve_width_padding_and_digit_grouping() {
        let mut file = VastFile::new(VastFileType::Verilog);
        let wide_hex = file
            .make_literal(
                "bits[128]:0xFFEEDDCCBBAA99887766554433221100",
                &LiteralFormat::Hex,
            )
            .expect("valid 128-bit hexadecimal literal");
        assert_eq!(
            file.emit_expression(&wide_hex),
            "128'hffee_ddcc_bbaa_9988_7766_5544_3322_1100"
        );

        let plain_hex = file
            .make_literal("bits[80]:0x10000", &LiteralFormat::UnsizedHex)
            .expect("valid unsized hexadecimal literal");
        assert_eq!(file.emit_expression(&plain_hex), "'h1_0000");

        let binary = file
            .make_literal("bits[9]:0b11", &LiteralFormat::Binary)
            .expect("valid binary literal");
        assert_eq!(file.emit_expression(&binary), "9'b0_0000_0011");

        let decimal = file
            .make_literal("bits[96]:42", &LiteralFormat::UnsignedDecimal)
            .expect("valid wide decimal literal");
        assert_eq!(file.emit_expression(&decimal), "96'd42");
    }

    /// Switches unpacked-array spelling according to the selected language
    /// mode.
    #[test]
    fn unpacked_array_dimensions_follow_the_selected_language() {
        let mut verilog = VastFile::new(VastFileType::Verilog);
        let verilog_module = verilog.add_module("arrays");
        let verilog_element = verilog.make_bit_vector_type(8, false).unwrap();
        let verilog_array = verilog
            .make_unpacked_array_type(verilog_element, &[2, 3])
            .unwrap();
        verilog
            .add_wire(verilog_module, "values", &verilog_array)
            .unwrap();
        assert_eq!(
            verilog.emit(),
            "module arrays;\n  wire [7:0] values[0:1][0:2];\nendmodule\n"
        );

        let mut system_verilog = VastFile::new(VastFileType::SystemVerilog);
        let system_verilog_module = system_verilog.add_module("arrays");
        let system_verilog_element = system_verilog.make_bit_vector_type(8, false).unwrap();
        let system_verilog_array = system_verilog
            .make_unpacked_array_type(system_verilog_element, &[2, 3])
            .unwrap();
        system_verilog
            .add_wire(system_verilog_module, "values", &system_verilog_array)
            .unwrap();
        assert_eq!(
            system_verilog.emit(),
            "module arrays;\n  wire [7:0] values[2][3];\nendmodule\n"
        );
    }

    /// Keeps nested unpacked-array wrappers in major-to-minor index order.
    #[test]
    fn nested_unpacked_array_dimensions_are_emitted_outermost_first() {
        for (file_type, dimensions) in [
            (VastFileType::Verilog, "[0:4][0:5][0:3][0:1][0:2]"),
            (VastFileType::SystemVerilog, "[5][6][4][2][3]"),
        ] {
            let mut file = VastFile::new(file_type);
            let module = file.add_module("nested_unpacked");
            let byte = file.make_bit_vector_type(8, false).unwrap();
            let innermost = file.make_unpacked_array_type(byte, &[2, 3]).unwrap();
            let middle = file.make_unpacked_array_type(innermost, &[4]).unwrap();
            let outermost = file.make_unpacked_array_type(middle, &[5, 6]).unwrap();
            file.add_wire(module, "values", &outermost).unwrap();

            assert_eq!(
                file.emit(),
                format!("module nested_unpacked;\n  wire [7:0] values{dimensions};\nendmodule\n")
            );
        }
    }

    /// Flattens packed wrapper groups without losing their major dimensions.
    #[test]
    fn nested_packed_array_dimensions_are_contiguous_and_outermost_first() {
        for file_type in [VastFileType::Verilog, VastFileType::SystemVerilog] {
            let mut file = VastFile::new(file_type);
            let module = file.add_module("nested_packed");
            let unsigned_byte = file.make_bit_vector_type(8, false).unwrap();
            let signed_byte = file.make_bit_vector_type(8, true).unwrap();
            let unsigned_scalar = file.make_scalar_type();
            let signed_scalar = file.make_bit_vector_type(1, true).unwrap();

            let inner_unsigned = file.make_packed_array_type(unsigned_byte, &[3, 4]).unwrap();
            let outer_unsigned = file
                .make_packed_array_type(inner_unsigned, &[2, 5])
                .unwrap();
            let inner_signed = file.make_packed_array_type(signed_byte, &[3, 4]).unwrap();
            let outer_signed = file.make_packed_array_type(inner_signed, &[2, 5]).unwrap();
            let inner_scalar = file.make_packed_array_type(unsigned_scalar, &[3]).unwrap();
            let outer_scalar = file.make_packed_array_type(inner_scalar, &[2]).unwrap();
            let inner_signed_scalar = file.make_packed_array_type(signed_scalar, &[3]).unwrap();
            let outer_signed_scalar = file
                .make_packed_array_type(inner_signed_scalar, &[2])
                .unwrap();

            file.add_wire(module, "unsigned_values", &outer_unsigned)
                .unwrap();
            file.add_wire(module, "signed_values", &outer_signed)
                .unwrap();
            file.add_wire(module, "scalar_values", &outer_scalar)
                .unwrap();
            file.add_wire(module, "signed_scalar_values", &outer_signed_scalar)
                .unwrap();

            assert_eq!(
                file.emit(),
                r#"module nested_packed;
  wire [1:0][4:0][2:0][3:0][7:0] unsigned_values;
  wire signed [1:0][4:0][2:0][3:0][7:0] signed_values;
  wire [1:0][2:0] scalar_values;
  wire signed [1:0][2:0] signed_scalar_values;
endmodule
"#
            );
        }
    }

    /// Retains external type spelling across nested packed ports and constants.
    #[test]
    fn nested_packed_external_types_keep_one_space_before_all_dimensions() {
        let mut file = VastFile::new(VastFileType::SystemVerilog);
        let module = file.add_module("nested_external");
        let external = file.make_extern_package_type("pkg", "payload_t");
        let inner = file.make_packed_array_type(external, &[3]).unwrap();
        let outer = file.make_packed_array_type(inner, &[2]).unwrap();
        let zero = file.make_unsized_decimal_literal(0);

        file.add_typed_parameter_port(module, "Payload", &outer, &zero)
            .unwrap();
        file.add_input(module, "request", &outer).unwrap();
        file.add_wire(module, "internal", &outer).unwrap();

        assert_eq!(
            file.emit(),
            r#"module nested_external #(
  parameter pkg::payload_t [1:0][2:0] Payload = 0
) (
  input pkg::payload_t [1:0][2:0] request
);
  wire pkg::payload_t [1:0][2:0] internal;
endmodule
"#
        );
    }

    /// Keeps packed and unpacked nesting independently ordered by major index.
    #[test]
    fn nested_unpacked_arrays_preserve_nested_packed_element_dimensions() {
        for (file_type, unpacked_dimensions) in [
            (VastFileType::Verilog, "[0:5][0:3][0:4]"),
            (VastFileType::SystemVerilog, "[6][4][5]"),
        ] {
            let mut file = VastFile::new(file_type);
            let module = file.add_module("mixed_arrays");
            let signed_byte = file.make_bit_vector_type(8, true).unwrap();
            let inner_packed = file.make_packed_array_type(signed_byte, &[3]).unwrap();
            let outer_packed = file.make_packed_array_type(inner_packed, &[2]).unwrap();
            let inner_unpacked = file
                .make_unpacked_array_type(outer_packed, &[4, 5])
                .unwrap();
            let outer_unpacked = file.make_unpacked_array_type(inner_unpacked, &[6]).unwrap();
            file.add_wire(module, "values", &outer_unpacked).unwrap();

            assert_eq!(
                file.emit(),
                format!(
                    "module mixed_arrays;\n  wire signed [1:0][2:0][7:0] \
                     values{unpacked_dimensions};\nendmodule\n"
                )
            );
        }
    }

    /// Emits external packed types without an incorrect wire/logic keyword.
    #[test]
    fn packed_external_types_keep_their_qualified_type_name() {
        let mut file = VastFile::new(VastFileType::SystemVerilog);
        let module = file.add_module("external");
        let external = file.make_extern_package_type("pkg", "payload_t");
        let packed = file.make_packed_array_type(external, &[2, 4]).unwrap();
        file.add_input(module, "payload", &packed).unwrap();

        assert_eq!(
            file.emit(),
            "module external(\n  input pkg::payload_t [1:0][3:0] payload\n);\n\nendmodule\n"
        );
    }

    /// Places parentheses around expression-based width casts when necessary.
    #[test]
    fn width_casts_parenthesize_composite_width_expressions() {
        let mut file = VastFile::new(VastFileType::SystemVerilog);
        let module = file.add_module("cast");
        let scalar = file.make_scalar_type();
        let a = file.add_input(module, "a", &scalar).unwrap().to_expr();
        let b = file.add_input(module, "b", &scalar).unwrap().to_expr();
        let width = file.make_add(&a, &b);
        let cast = file.make_width_cast(&width, &a);

        assert_eq!(file.emit_expression(&cast), "(a + b)'(a)");
    }
}
