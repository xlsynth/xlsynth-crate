// SPDX-License-Identifier: Apache-2.0

//! Generate typed VAST assignments and predict their bits before rendering.
//! Comparing the simulators alone would miss a well-formed but wrong emission.

#[path = "../../tests/common/vastly.rs"]
mod vastly;

use num_bigint::{BigInt, Sign};
use xlsynth_test_helpers::rtl_sim::{Bindings, bindings, check_combinational_rtl_with_icarus};
use xlsynth_vast::{Expr, LiteralFormat, VastFile, VastFileType, VastModule};

/// Generate an assignment and check the emitted RTL against its predicted bits.
pub fn check(data: &[u8]) {
    // Reuse short inputs so the first few mutations can vary the entire
    // assignment, even in a five-second run starting with an empty corpus.
    let mut choices = Choices(data.iter().copied().cycle());
    let dialect = if choices.flag() {
        VastFileType::SystemVerilog
    } else {
        VastFileType::Verilog
    };
    let mut dut = Dut::new(dialect);
    let mut lhs = choices.operand(&mut dut, "a");
    for _ in 0..choices.pick(4) {
        lhs.cast(&mut dut.file, choices.cast(dialect));
    }
    let dst_width = choices.width();
    let dst_signed = choices.flag();
    let outer = choices.cast(dialect);
    let op = match choices.pick(ARITHMETIC.len() + 2) {
        0 => Operation::Identity,
        1 => Operation::Shift(match choices.pick(4) {
            0 => lhs.bits.len() - 1,
            1 => lhs.bits.len(),
            2 => lhs.bits.len() + 1,
            _ => choices.pick(256),
        }),
        n => Operation::Binary(ARITHMETIC[n - 2], choices.operand(&mut dut, "b")),
    };
    dut.check(lhs, op, outer, dst_width, dst_signed);
}

/// A single combinational module and the values driving its input ports.
struct Dut {
    file: VastFile,
    module: VastModule,
    inputs: Bindings,
}

impl Dut {
    fn new(dialect: VastFileType) -> Self {
        let mut file = VastFile::new(dialect);
        let module = file.add_module("dut").unwrap();
        Self {
            file,
            module,
            inputs: Bindings::new(),
        }
    }

    /// Emit an assignment, including any outer cast that controls the
    /// evaluation width of the arithmetic inside it.
    fn check(
        mut self,
        mut lhs: Value,
        op: Operation,
        outer: Cast,
        dst_width: usize,
        dst_signed: bool,
    ) {
        let f = &mut self.file;
        let dst_type = f
            .make_bit_vector_type(dst_width as i64, dst_signed)
            .unwrap();
        let y = f.add_output(self.module, "y", &dst_type).unwrap();
        let context_width = match outer {
            Cast::None => dst_width,
            Cast::Width(w) => w,
            Cast::Signing(_) | Cast::Concat => 0, // self-determined operand
        };

        // Vastly does not implement **. The pinned Icarus build also has
        // runtime bugs in division and power. Keep constant folding covered.
        let check_vastly = !matches!(op, Operation::Binary(Op::Power, _));
        let mut check_icarus = true;
        match op {
            Operation::Identity => (),
            Operation::Shift(amount) => lhs.shift(f, amount, context_width),
            Operation::Binary(op, mut rhs) => {
                if !self.inputs.is_empty() {
                    if op == Op::Power && lhs.hits_icarus_power_bug(&rhs, context_width) {
                        rhs.cast(f, Cast::Signing(false));
                    }
                    if op == Op::Div && lhs.hits_icarus_div_bug(&rhs, context_width) {
                        check_icarus = false;
                    }
                }
                lhs.arithmetic(f, op, rhs, context_width);
            }
        }
        lhs.cast(f, outer);
        let assign = f.make_continuous_assignment(&y.to_expr(), &lhs.expr);
        f.add_member_continuous_assignment(self.module, assign);
        let expected = resize(&lhs.bits, dst_width, lhs.signed);
        let cases = [(self.inputs, bindings(&[("y", &expected)]))];
        let source = f.emit();
        if check_vastly {
            vastly::check_combinational_rtl_with_vastly(&source, &cases);
        }
        if check_icarus {
            check_combinational_rtl_with_icarus(&source, "dut", &cases);
        }
    }
}

enum Operation {
    Identity,
    Shift(usize),
    Binary(Op, Value),
}

/// Each expression is paired with its expected MSB-first bits and signedness.
struct Value {
    expr: Expr,
    bits: String,
    signed: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Power,
}

const ARITHMETIC: [Op; 6] = [Op::Add, Op::Sub, Op::Mul, Op::Div, Op::Mod, Op::Power];

enum Cast {
    None,
    Signing(bool),
    Width(usize),
    Concat,
}

impl Value {
    /// Track signedness and width independently across cast boundaries.
    fn cast(&mut self, f: &mut VastFile, cast: Cast) {
        match cast {
            Cast::None => (),
            Cast::Signing(signed) => {
                self.signed = signed;
                self.expr = if signed {
                    f.make_signed_cast(&self.expr)
                } else {
                    f.make_unsigned_cast(&self.expr)
                };
            }
            Cast::Width(w) => {
                self.bits = resize(&self.bits, w, self.signed);
                self.expr = f.make_width_cast_i64(w as i64, &self.expr);
            }
            Cast::Concat => {
                self.signed = false;
                self.expr = f.make_concat(&[&self.expr]);
            }
        }
    }

    /// Extend the left operand to the evaluation width before shifting.
    fn shift(&mut self, f: &mut VastFile, amount: usize, context_width: usize) {
        let rhs = f.make_unsized_decimal_literal(amount as i32);
        self.expr = f.make_shra(&self.expr, &rhs);
        let w = self.bits.len().max(context_width);
        let extended = resize(&self.bits, w, self.signed);
        let n = amount.min(w);
        let fill = if self.signed { &extended[..1] } else { "0" };
        self.bits = fill.repeat(n) + &extended[..w - n];
    }

    /// Icarus #1795, section 2. The quotient mask overflows in div_mod.
    /// https://github.com/steveicarus/iverilog/issues/1795
    /// For example, (2^64 + 1) / 1 evaluates to zero on 65-bit inputs.
    fn hits_icarus_div_bug(&self, rhs: &Value, context_width: usize) -> bool {
        let w = self.bits.len().max(rhs.bits.len()).max(context_width);
        w > 64
            && !(self.signed && rhs.signed)
            && integer(&rhs.bits, false) == Some(BigInt::from(1u8))
            && integer(&self.bits, false).is_some_and(|a| a > (BigInt::from(1u8) << (w - 1)))
    }

    /// The pinned VVP reads the base as a signed 32-bit integer. Retest
    /// these cases when updating to a build with both upstream fixes.
    /// https://github.com/steveicarus/iverilog/issues/1942
    /// https://github.com/steveicarus/iverilog/issues/1984
    fn hits_icarus_power_bug(&self, rhs: &Value, context_width: usize) -> bool {
        if !integer(&rhs.bits, rhs.signed).is_some_and(|b| b.sign() == Sign::Minus) {
            return false;
        }
        let Some(a) = integer(&self.bits, self.signed) else {
            return false;
        };
        let w = self.bits.len().max(context_width);
        if w > 32 {
            // Conversion fails and returns a zero power even for 0, 1, -1.
            (BigInt::from(-1)..=BigInt::from(1)).contains(&a)
        } else {
            // Unsigned all-ones is misread as -1. At width one both give 1.
            w > 1 && !self.signed && a == (BigInt::from(1) << w) - 1
        }
    }

    /// Arithmetic uses a common width and is signed only if both operands
    /// are signed. For power, the exponent has its own width and signedness.
    fn arithmetic(&mut self, f: &mut VastFile, op: Op, rhs: Value, context_width: usize) {
        self.expr = match op {
            Op::Add => f.make_add(&self.expr, &rhs.expr),
            Op::Sub => f.make_sub(&self.expr, &rhs.expr),
            Op::Mul => f.make_mul(&self.expr, &rhs.expr),
            Op::Div => f.make_div(&self.expr, &rhs.expr),
            Op::Mod => f.make_mod(&self.expr, &rhs.expr),
            Op::Power => f.make_power(&self.expr, &rhs.expr),
        };
        let mut w = self.bits.len().max(context_width);
        let rhs_signed = if op == Op::Power {
            rhs.signed
        } else {
            w = w.max(rhs.bits.len());
            self.signed &= rhs.signed;
            self.signed
        };
        let result = integer(&self.bits, self.signed)
            .zip(integer(&rhs.bits, rhs_signed))
            .and_then(|(a, b)| op.evaluate(a, b, w));
        self.bits = match result {
            Some(result) => {
                let mask = (BigInt::from(1u8) << w) - 1u8;
                format!("{:0w$b}", result & mask)
            }
            None => "x".repeat(w),
        };
    }
}

impl Op {
    /// Return the integer result before truncation, or None for all X.
    /// BigInt division truncates toward zero, as in Verilog.
    fn evaluate(self, a: BigInt, b: BigInt, width: usize) -> Option<BigInt> {
        match self {
            Op::Add => Some(a + b),
            Op::Sub => Some(a - b),
            Op::Mul => Some(a * b),
            Op::Div | Op::Mod if b == BigInt::ZERO => None,
            Op::Div => Some(a / b),
            Op::Mod => Some(a % b),
            // A negative integer power truncates to zero except at 0 and ±1.
            Op::Power if b.sign() == Sign::Minus => match a {
                a if a == BigInt::ZERO => None,
                a if a == BigInt::from(1) => Some(a),
                a if a == BigInt::from(-1) => Some(if b.bit(0) { a } else { -a }),
                _ => Some(BigInt::ZERO),
            },
            // Modular exponentiation bounds the result even for a 257-bit
            // exponent.
            Op::Power => Some(a.modpow(&b, &(BigInt::from(1u8) << width))),
        }
    }
}

/// Resize an MSB-first bit string without consulting either evaluator.
fn resize(bits: &str, width: usize, signed: bool) -> String {
    if width <= bits.len() {
        return bits[bits.len() - width..].to_owned();
    }
    let fill = if signed { &bits[..1] } else { "0" };
    fill.repeat(width - bits.len()) + bits
}

/// Interpret known bits at arbitrary width. X or Z makes arithmetic unknown.
fn integer(bits: &str, signed: bool) -> Option<BigInt> {
    let value = BigInt::parse_bytes(bits.as_bytes(), 2)?;
    Some(if signed && bits.starts_with('1') {
        value - (BigInt::from(1u8) << bits.len())
    } else {
        value
    })
}

struct Choices<I>(I);

impl<I: Iterator<Item = u8>> Choices<I> {
    fn byte(&mut self) -> u8 {
        self.0.next().unwrap_or_default()
    }
    fn pick(&mut self, count: usize) -> usize {
        // Selecting a bit in a 257-bit vector needs more than one byte.
        let n = if count <= 256 {
            usize::from(self.byte())
        } else {
            usize::from(u16::from_le_bytes([self.byte(), self.byte()]))
        };
        n % count
    }
    fn flag(&mut self) -> bool {
        self.pick(2) != 0
    }

    /// Exercise scalars, common machine-word boundaries and arbitrary widths.
    fn width(&mut self) -> usize {
        const BOUNDARIES: [usize; 12] = [31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257];
        match self.pick(5) {
            0 => 1,
            1 => 1 + self.pick(16),
            2 | 3 => BOUNDARIES[self.pick(BOUNDARIES.len())],
            _ => 1 + self.pick(256),
        }
    }

    /// Mix arbitrary bits with boundaries of the signed and unsigned ranges.
    fn bits(&mut self, width: usize) -> String {
        match self.pick(8) {
            0 => "0".repeat(width),
            1 => "1".repeat(width),
            2 => "1".to_owned() + &"0".repeat(width - 1),
            3 => "0".to_owned() + &"1".repeat(width - 1),
            _ => {
                let mut bits = String::with_capacity(width + 7);
                while bits.len() < width {
                    bits.push_str(&format!("{:08b}", self.byte()));
                }
                bits.truncate(width);
                bits
            }
        }
    }

    /// Only SystemVerilog has a size cast.
    fn cast(&mut self, dialect: VastFileType) -> Cast {
        match self.pick(5) {
            0 => Cast::Signing(true),
            1 => Cast::Signing(false),
            2 if dialect == VastFileType::SystemVerilog => Cast::Width(self.width()),
            3 => Cast::Concat,
            _ => Cast::None,
        }
    }

    /// Supply VAST a sized bit pattern and request a decimal representation.
    fn literal(&mut self, f: &mut VastFile) -> Value {
        let width = self.width();
        let bits = self.bits(width);
        let signed = self.flag();
        let format = if signed {
            LiteralFormat::SignedDecimal
        } else {
            LiteralFormat::UnsignedDecimal
        };
        let expr = f
            .make_literal(&format!("bits[{width}]:0b{bits}"), &format)
            .unwrap();
        Value { expr, bits, signed }
    }

    /// Choose a literal, a whole input, or one of VAST's three select forms.
    fn operand(&mut self, dut: &mut Dut, name: &str) -> Value {
        let f = &mut dut.file;
        let kind = self.pick(5);
        if kind == 0 {
            return self.literal(f);
        }
        let width = self.width();
        let signed = self.flag();
        let ty = if self.flag() {
            let w = f.make_unsized_decimal_literal(width as i32);
            f.make_bit_vector_type_expr(&w, signed).unwrap()
        } else {
            f.make_bit_vector_type(width as i64, signed).unwrap()
        };
        let a = f.add_input(dut.module, name, &ty).unwrap();
        let mut bits = self.bits(width);
        if self.flag() {
            let pos = self.pick(width);
            bits.replace_range(pos..=pos, if self.flag() { "x" } else { "z" });
        }
        dut.inputs.extend(bindings(&[(name, &bits)]));
        if kind == 1 {
            return Value {
                expr: a.to_expr(),
                bits,
                signed,
            };
        }
        let lo = self.pick(width);
        let len = if kind == 2 {
            1
        } else {
            1 + self.pick(width - lo)
        };
        let a = a.to_indexable_expr();
        let expr = match kind {
            2 => f.make_index(&a, lo as i64).to_expr(),
            3 => f.make_slice(&a, (lo + len - 1) as i64, lo as i64).to_expr(),
            _ => {
                let base = f.make_unsized_decimal_literal(lo as i32);
                f.make_indexed_part_select(&a, &base, len as i64)
            }
        };
        let bits = bits[width - lo - len..width - lo].to_owned();
        Value {
            expr,
            bits,
            signed: false,
        }
    }
}

#[cfg(test)]
mod icarus_workarounds;
#[cfg(test)]
mod tests;
