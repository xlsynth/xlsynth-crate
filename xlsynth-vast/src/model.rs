// SPDX-License-Identifier: Apache-2.0

//! File-owned Verilog AST nodes and lightweight, copyable node handles.

use std::collections::{BTreeSet, HashSet};

/// Selects the spelling rules used when emitting a hardware description.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VastFileType {
    Verilog,
    SystemVerilog,
}

/// Describes the direction of a module port.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModulePortDirection {
    Input,
    Output,
    InOut,
}

/// Selects the declaration keyword for a Verilog definition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DataKind {
    Reg,
    Wire,
    Logic,
    Integer,
    Int,
    User,
    UntypedEnum,
    Genvar,
}

/// Selects the SystemVerilog `parameter` or `localparam` declaration keyword.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ParameterKind {
    Parameter,
    Localparam,
}

/// A value expression or data type supplied at a SystemVerilog argument
/// boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SvArgument {
    /// An ordinary value expression.
    Value(Expr),
    /// A data type, such as an instance type parameter or `$bits` argument.
    Type(VastDataType),
}

/// Unit suffix used by SystemVerilog time literals and declarations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TimeUnit {
    Seconds,
    Milliseconds,
    Microseconds,
    Nanoseconds,
    Picoseconds,
    Femtoseconds,
}

impl TimeUnit {
    /// Returns the SystemVerilog spelling of this time unit.
    pub(crate) fn suffix(self) -> &'static str {
        match self {
            Self::Seconds => "s",
            Self::Milliseconds => "ms",
            Self::Microseconds => "us",
            Self::Nanoseconds => "ns",
            Self::Picoseconds => "ps",
            Self::Femtoseconds => "fs",
        }
    }

    /// Returns this unit's base-ten exponent relative to one femtosecond.
    fn femtosecond_exponent(self) -> u8 {
        match self {
            Self::Seconds => 15,
            Self::Milliseconds => 12,
            Self::Microseconds => 9,
            Self::Nanoseconds => 6,
            Self::Picoseconds => 3,
            Self::Femtoseconds => 0,
        }
    }
}

/// Legal magnitudes for a SystemVerilog timeunit or timeprecision declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TimeScaleMagnitude {
    One,
    Ten,
    Hundred,
}

impl TimeScaleMagnitude {
    /// Returns the numeric spelling of this legal time-scale magnitude.
    pub(crate) fn value(self) -> u16 {
        match self {
            Self::One => 1,
            Self::Ten => 10,
            Self::Hundred => 100,
        }
    }

    /// Returns the base-ten exponent represented by this magnitude.
    fn exponent(self) -> u8 {
        match self {
            Self::One => 0,
            Self::Ten => 1,
            Self::Hundred => 2,
        }
    }
}

/// A legal SystemVerilog time-scale value such as `1ps` or `100fs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TimeScaleValue {
    pub magnitude: TimeScaleMagnitude,
    pub unit: TimeUnit,
}

impl TimeScaleValue {
    /// Returns the magnitude's base-ten exponent in femtoseconds for precision
    /// comparisons.
    pub(crate) fn femtosecond_exponent(self) -> u8 {
        self.unit.femtosecond_exponent() + self.magnitude.exponent()
    }
}

/// Distinguishes the supported procedural block forms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AlwaysKind {
    AlwaysFF,
    AlwaysAt,
    AlwaysComb,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Id {
    pub(crate) file_id: u64,
    pub(crate) index: usize,
}

macro_rules! define_handle {
    ($name:ident, $description:literal) => {
        #[doc = $description]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub struct $name(pub(crate) Id);
    };
}

define_handle!(
    VastModule,
    "Identifies a module owned by a [`crate::VastFile`]."
);
define_handle!(
    VastFunction,
    "Identifies a SystemVerilog function owned by a [`crate::VastFile`]."
);
define_handle!(
    ModulePort,
    "Identifies a module port owned by a [`crate::VastFile`]."
);
define_handle!(
    VastDataType,
    "Identifies a data type owned by a [`crate::VastFile`]."
);
define_handle!(
    LogicRef,
    "References a named logic expression owned by a file."
);
define_handle!(
    Expr,
    "References an expression owned by a [`crate::VastFile`]."
);
define_handle!(
    IndexableExpr,
    "References an expression suitable for indexing."
);
define_handle!(
    Slice,
    "References a part-select expression owned by a file."
);
define_handle!(Index, "References a bit-select expression owned by a file.");
define_handle!(
    Instantiation,
    "Identifies a module instantiation owned by a file."
);
define_handle!(
    BlankLine,
    "Identifies a reusable blank-line formatting artifact."
);
define_handle!(
    InlineVerilogStatement,
    "Identifies inline Verilog text owned by a file."
);
define_handle!(Comment, "Identifies a Verilog line-comment artifact.");
define_handle!(MacroRef, "References a preprocessor macro expression.");
define_handle!(MacroStatement, "Identifies a preprocessor macro statement.");
define_handle!(ContinuousAssignment, "Identifies a continuous assignment.");
define_handle!(VastAlwaysBase, "Identifies a procedural always block.");
define_handle!(
    VastStatementBlock,
    "Identifies a sequence of procedural statements."
);
define_handle!(VastStatement, "Identifies a reusable assignment statement.");
define_handle!(Conditional, "Identifies an if/else conditional statement.");
define_handle!(CaseStatement, "Identifies a case statement and its arms.");
define_handle!(
    GenerateLoop,
    "Identifies a generate loop and its module members."
);
define_handle!(ParameterRef, "References a module parameter expression.");
define_handle!(LocalparamRef, "References a local parameter expression.");
define_handle!(Def, "Identifies a typed declaration owned by a file.");

impl LogicRef {
    /// Returns this named reference as an ordinary expression.
    pub fn to_expr(&self) -> Expr {
        Expr(self.0)
    }

    /// Returns this named reference as an indexable expression.
    pub fn to_indexable_expr(&self) -> IndexableExpr {
        IndexableExpr(self.0)
    }
}

impl IndexableExpr {
    /// Returns the indexable expression as an ordinary expression.
    pub fn to_expr(&self) -> Expr {
        Expr(self.0)
    }
}

impl Slice {
    /// Returns the part select as an ordinary expression.
    pub fn to_expr(&self) -> Expr {
        Expr(self.0)
    }
}

impl Index {
    /// Returns the bit select as an ordinary expression.
    pub fn to_expr(&self) -> Expr {
        Expr(self.0)
    }

    /// Allows a multidimensional bit select to be indexed again.
    pub fn to_indexable_expr(&self) -> IndexableExpr {
        IndexableExpr(self.0)
    }
}

impl ParameterRef {
    /// Returns this parameter reference as an ordinary expression.
    pub fn to_expr(&self) -> Expr {
        Expr(self.0)
    }

    /// Returns this parameter reference as an indexable expression.
    pub fn to_indexable_expr(&self) -> IndexableExpr {
        IndexableExpr(self.0)
    }
}

impl LocalparamRef {
    /// Returns this local parameter reference as an ordinary expression.
    pub fn to_expr(&self) -> Expr {
        Expr(self.0)
    }
}

impl MacroRef {
    /// Returns this macro reference as an ordinary expression.
    pub fn to_expr(&self) -> Expr {
        Expr(self.0)
    }
}

/// Ordered arenas containing all nodes belonging to one Verilog file.
#[derive(Default, Debug)]
pub(crate) struct Ast {
    pub(crate) file_items: Vec<FileItem>,
    pub(crate) modules: Vec<ModuleData>,
    pub(crate) functions: Vec<FunctionData>,
    pub(crate) expressions: Vec<ExprData>,
    pub(crate) data_types: Vec<TypeData>,
    pub(crate) ports: Vec<PortData>,
    pub(crate) blocks: Vec<BlockData>,
    pub(crate) conditionals: Vec<ConditionalData>,
    pub(crate) cases: Vec<CaseData>,
    pub(crate) generates: Vec<GenerateData>,
    pub(crate) always: Vec<AlwaysData>,
    pub(crate) instantiations: Vec<InstantiationData>,
    pub(crate) defs: Vec<DefData>,
    pub(crate) artifacts: Vec<Artifact>,
    pub(crate) assignments: Vec<AssignmentData>,
}

#[derive(Clone, Debug)]
pub(crate) enum FileItem {
    Module(VastModule),
    Include(String),
    Import(PackageImport),
    Comment(String),
    BlankLine,
}

#[derive(Clone, Debug)]
pub(crate) struct ModuleData {
    pub(crate) name: String,
    pub(crate) imports: Vec<PackageImport>,
    pub(crate) parameter_ports: Vec<ParameterPortData>,
    pub(crate) ports: Vec<ModulePort>,
    pub(crate) members: Vec<MemberData>,
    pub(crate) defined_names: BTreeSet<String>,
    pub(crate) nets: HashSet<Expr>,
}

/// A package import in a compilation unit or module scope.
#[derive(Clone, Debug)]
pub(crate) struct PackageImport {
    pub(crate) package: String,
    pub(crate) item: String,
}

/// An ordered value or type parameter in a module's parameter-port list.
#[derive(Clone, Debug)]
pub(crate) struct ParameterPortData {
    pub(crate) name: String,
    pub(crate) kind: ParameterKind,
    pub(crate) declaration: ParameterPortDeclaration,
}

/// The declared value type or default type of a parameter-port entry.
#[derive(Clone, Debug)]
pub(crate) enum ParameterPortDeclaration {
    Value {
        data_type: Option<VastDataType>,
        default: Option<Expr>,
    },
    Type {
        default: Option<VastDataType>,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct PortData {
    pub(crate) direction: ModulePortDirection,
    pub(crate) name: String,
    pub(crate) data_type: VastDataType,
    pub(crate) kind: DataKind,
    pub(crate) logic_ref: LogicRef,
}

#[derive(Clone, Debug)]
pub(crate) struct FunctionData {
    pub(crate) name: String,
    pub(crate) result_type: VastDataType,
    pub(crate) result_ref: LogicRef,
    pub(crate) inputs: Vec<FunctionInputData>,
    pub(crate) locals: Vec<FunctionLocalData>,
    pub(crate) body: VastStatementBlock,
    pub(crate) defined_names: BTreeSet<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct FunctionInputData {
    pub(crate) kind: DataKind,
    pub(crate) name: String,
    pub(crate) data_type: VastDataType,
}

#[derive(Clone, Debug)]
pub(crate) struct FunctionLocalData {
    pub(crate) kind: DataKind,
    pub(crate) name: String,
    pub(crate) data_type: VastDataType,
}

/// Information needed to check constant widths and indices without narrowing
/// arbitrary-width negative values to a host integer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LiteralValue {
    Negative,
    Nonnegative(i64),
    Unknown,
}

impl From<i64> for LiteralValue {
    fn from(value: i64) -> Self {
        if value < 0 {
            Self::Negative
        } else {
            Self::Nonnegative(value)
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum ExprData {
    Name {
        name: String,
        data_type: Option<VastDataType>,
    },
    ExternalValue {
        package: Option<String>,
        name: String,
    },
    Literal {
        text: String,
        value: LiteralValue,
    },
    StringLiteral {
        value: String,
    },
    TimeLiteral {
        magnitude: String,
        unit: TimeUnit,
    },
    InlineVerilog {
        text: String,
    },
    Unary {
        op: UnaryOp,
        arg: Expr,
    },
    Binary {
        op: BinaryOp,
        lhs: Expr,
        rhs: Expr,
    },
    Ternary {
        condition: Expr,
        consequent: Expr,
        alternate: Expr,
    },
    Index {
        subject: Expr,
        index: Expr,
    },
    Slice {
        subject: Expr,
        hi: Expr,
        lo: Expr,
    },
    IndexedPartSelect {
        subject: Expr,
        start: Expr,
        width: i64,
    },
    Concat {
        replication: Option<Expr>,
        elements: Vec<Expr>,
    },
    ArrayAssignmentPattern(Vec<Expr>),
    StructAssignmentPattern(Vec<(String, Expr)>),
    WidthCast {
        width: Expr,
        value: Expr,
    },
    SigningCast {
        signed: bool,
        value: Expr,
    },
    TypeCast {
        data_type: VastDataType,
        value: Expr,
    },
    PosEdge(Expr),
    NegEdge(Expr),
    Macro {
        name: String,
        args: Option<Vec<SvArgument>>,
    },
    FunctionCall {
        name: String,
        args: Vec<SvArgument>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UnaryOp {
    Negate,
    BitwiseNot,
    LogicalNot,
    AndReduce,
    OrReduce,
    XorReduce,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Power,
    BitwiseAnd,
    BitwiseOr,
    BitwiseXor,
    Shll,
    Shra,
    Shrl,
    Ne,
    CaseNe,
    Eq,
    CaseEq,
    Ge,
    Gt,
    Le,
    Lt,
    LogicalAnd,
    LogicalOr,
    NeX,
    EqX,
}

/// Keeps Verilog `integer` and SystemVerilog `int` semantically distinct.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IntegerTypeKind {
    Integer,
    Int,
    Byte,
    Shortint,
    Longint,
    Time,
}

impl IntegerTypeKind {
    /// Returns this built-in integer atom's keyword.
    pub(crate) fn keyword(self) -> &'static str {
        match self {
            Self::Integer => "integer",
            Self::Int => "int",
            Self::Byte => "byte",
            Self::Shortint => "shortint",
            Self::Longint => "longint",
            Self::Time => "time",
        }
    }

    /// Returns this built-in integer atom's bit width.
    pub(crate) fn bit_width(self) -> i64 {
        match self {
            Self::Byte => 8,
            Self::Shortint => 16,
            Self::Integer | Self::Int => 32,
            Self::Longint | Self::Time => 64,
        }
    }
}

/// Distinguishes SystemVerilog two-state bit from four-state logic storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LogicState {
    TwoState,
    FourState,
}

#[derive(Clone, Debug)]
pub(crate) enum TypeData {
    String,
    Scalar {
        signed: bool,
        state: LogicState,
    },
    BitVector {
        width: Expr,
        width_value: Option<i64>,
        signed: bool,
        state: LogicState,
    },
    Extern {
        package: Option<String>,
        name: String,
    },
    Integer {
        signed: bool,
        kind: IntegerTypeKind,
    },
    PackedArray {
        element: VastDataType,
        dimensions: Vec<i64>,
    },
    UnpackedArray {
        element: VastDataType,
        dimensions: Vec<i64>,
    },
}

#[derive(Clone, Debug)]
pub(crate) enum MemberData {
    TimeUnit(TimeScaleValue),
    TimePrecision(TimeScaleValue),
    Declaration {
        kind: DataKind,
        name: String,
        data_type: VastDataType,
    },
    ContinuousAssignment {
        lhs: Expr,
        rhs: Expr,
    },
    Tran {
        name: String,
        width: usize,
        left: Expr,
        right: Expr,
    },
    Instantiation(Instantiation),
    Import(PackageImport),
    Function(VastFunction),
    Always(VastAlwaysBase),
    Generate(GenerateLoop),
    Parameter {
        local: bool,
        def: Option<Def>,
        name: String,
        rhs: Expr,
        int_kind: bool,
    },
    TypeParameter {
        kind: ParameterKind,
        name: String,
        default: VastDataType,
    },
    Conditional(Conditional),
    Comment(String),
    BlankLine,
    Inline(String),
    Macro {
        expr: Expr,
        semicolon: bool,
    },
}

#[derive(Clone, Debug, Default)]
pub(crate) struct BlockData {
    pub(crate) statements: Vec<StatementData>,
}

#[derive(Clone, Debug)]
pub(crate) enum StatementData {
    BlockingAssignment { lhs: Expr, rhs: Expr },
    NonblockingAssignment { lhs: Expr, rhs: Expr },
    ContinuousAssignment { lhs: Expr, rhs: Expr },
    Conditional(Conditional),
    Case(CaseStatement),
    Comment(String),
    BlankLine,
    Inline(String),
}

#[derive(Clone, Debug)]
pub(crate) struct ConditionalData {
    pub(crate) condition: Expr,
    pub(crate) consequent: VastStatementBlock,
    pub(crate) alternates: Vec<(Option<Expr>, VastStatementBlock)>,
}

#[derive(Clone, Debug)]
pub(crate) struct CaseData {
    pub(crate) wildcard_z: bool,
    pub(crate) unique: bool,
    pub(crate) selector: Expr,
    pub(crate) arms: Vec<(Option<Expr>, VastStatementBlock)>,
}

#[derive(Clone, Debug)]
pub(crate) struct GenerateData {
    pub(crate) genvar: LogicRef,
    pub(crate) name: String,
    pub(crate) start: Expr,
    pub(crate) end: Expr,
    pub(crate) label: Option<String>,
    pub(crate) members: Vec<MemberData>,
}

#[derive(Clone, Debug)]
pub(crate) struct AlwaysData {
    pub(crate) kind: AlwaysKind,
    pub(crate) sensitivity_list: Vec<Expr>,
    pub(crate) block: VastStatementBlock,
}

#[derive(Clone, Debug)]
pub(crate) struct InstantiationData {
    pub(crate) module_name: String,
    pub(crate) instance_name: String,
    pub(crate) parameters: Vec<(String, SvArgument)>,
    pub(crate) ports: Vec<(String, Option<Expr>)>,
}

#[derive(Clone, Debug)]
pub(crate) struct DefData {
    pub(crate) name: String,
    pub(crate) kind: DataKind,
    pub(crate) data_type: VastDataType,
}

#[derive(Clone, Debug)]
pub(crate) enum Artifact {
    BlankLine,
    Comment(String),
    Inline(String),
    MacroStatement { expr: Expr, semicolon: bool },
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AssignmentData {
    pub(crate) lhs: Expr,
    pub(crate) rhs: Expr,
    pub(crate) nonblocking: bool,
}
