// SPDX-License-Identifier: Apache-2.0

use std::sync::LazyLock;
use xlsynth_pir_compiler::expr::Program;

static IR: LazyLock<String> = LazyLock::new(|| {
    Program::dslx_to_ir(
        r#"
import float64 as f;
import apfloat as ap;
import f64_div;
type F = f::F64;

fn square(x: F) -> F { f::mul(x, x) }

pub fn norm(x: F, y: F) -> F { f::add(square(x), square(y)) }
pub fn quotient(x: F, y: F) -> F { f64_div::div(x, y) }
pub fn multiply(x: F, y: F) -> F { f::mul(x, y) }
pub fn ceiling(x: F) -> F { f::ceil_with_denorms(x) }
pub fn floor(x: F) -> F { f::floor_with_denorms(x) }
pub fn away(x: F) -> F { f::round<ap::RoundStyle::TIES_TO_AWAY>(x) }
pub fn even(x: F) -> F { f::round(x) }
pub fn fused(a: F, b: F, c: F) -> F { f::fma(a, b, c) }
pub fn choose(x: F, y: F) -> F { if f::lt_2(x, y) { x } else { y } }
pub fn narrow(x: F) -> F {
  let y = ap::downcast<u32:23, u32:8>(x, ap::RoundStyle::TIES_TO_EVEN);
  ap::upcast_with_denorms<u32:11, u32:52>(y)
}
"#,
    )
    .unwrap()
});

#[test]
fn compiled_functions_borrow_the_program_and_can_run_concurrently() {
    let program = Program::from_ir(&IR.clone()).unwrap();
    let norm = program.function("norm").unwrap();
    assert_eq!(norm.arity(), 2);
    assert!(program.function("unknown").is_none());
    let index = program.function_index("norm").unwrap();
    assert_eq!(program.function_at(index).unwrap().eval(&[3., 4.]), 25.);
    std::thread::scope(|scope| {
        for i in 1..=4 {
            scope.spawn(move || {
                for j in 1..=256 {
                    assert_eq!(norm.eval(&[i as f64, j as f64]), (i * i + j * j) as f64);
                }
            });
        }
    });
}

#[test]
fn division_preserves_subnormals_and_arithmetic_flushes_them() {
    let program = Program::from_ir(&IR).unwrap();
    let div = program.function("quotient").unwrap();
    let mul = program.function("multiply").unwrap();
    let half_min = f64::MIN_POSITIVE / 2.;
    assert_eq!(div.eval(&[f64::MIN_POSITIVE, 2.]), half_min);
    assert_eq!(div.eval(&[half_min, 0.5]), f64::MIN_POSITIVE);
    assert_eq!(mul.eval(&[half_min, 2.]), 0.);
    assert_eq!(
        mul.eval(&[-f64::MIN_POSITIVE, 0.5]).to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(div.eval(&[0., 0.]).to_bits(), 0x7ff8_0000_0000_0000);
    assert_eq!(div.eval(&[1., -0.]), f64::NEG_INFINITY);
    let choose = program.function("choose").unwrap();
    assert_eq!(choose.eval(&[-half_min, 0.]).to_bits(), 0);
}

#[test]
fn rounding_boundaries_and_fused_multiply_add() {
    let program = Program::from_ir(&IR).unwrap();
    for x in [
        0.,
        -0.,
        -2.5,
        2.5,
        0.5_f64.next_down(),
        0.5,
        1e100,
        f64::INFINITY,
    ] {
        assert_eq!(
            program.function("away").unwrap().eval(&[x]).to_bits(),
            x.round().to_bits()
        );
        assert_eq!(
            program.function("even").unwrap().eval(&[x]).to_bits(),
            x.round_ties_even().to_bits()
        );
        assert_eq!(
            program.function("narrow").unwrap().eval(&[x]).to_bits(),
            ((x as f32) as f64).to_bits()
        );
    }
    for op in ["away", "even", "narrow", "floor", "ceiling"] {
        let nan = f64::from_bits(0xfff0_0000_0000_0001);
        assert_eq!(
            program.function(op).unwrap().eval(&[nan]).to_bits(),
            0x7ff8_0000_0000_0000
        );
    }
    let tiny = f32::from_bits(1) as f64;
    assert_eq!(program.function("narrow").unwrap().eval(&[tiny]), tiny);
    let x = 1. + f64::EPSILON;
    assert_eq!(
        program.function("fused").unwrap().eval(&[x, x, -(x * x)]),
        f64::EPSILON.powi(2)
    );
}

#[test]
fn invalid_and_unsupported_inputs_fail_during_setup() {
    assert!(Program::from_ir("not an IR package").is_err());
    assert!(Program::from_dslx("pub fn add(x: u32) -> u32 { x }").is_err());
    assert!(Program::from_dslx("bad\0source").is_err());
    assert!(Program::from_ir(&IR.replace("__float64__mul", "__unknown__mul")).is_err());
    assert!(
        Program::from_ir(&IR.replace("to_apply=__float64__mul", "to_apply=__formula__multiply"))
            .is_err()
    );
}

#[test]
#[should_panic(expected = "wrong expression argument count")]
fn arity_is_checked_before_native_calls() {
    Program::from_ir(&IR)
        .unwrap()
        .function("norm")
        .unwrap()
        .eval(&[1.0]);
}
