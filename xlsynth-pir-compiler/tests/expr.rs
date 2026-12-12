// SPDX-License-Identifier: Apache-2.0

use xlsynth_pir_compiler::CompilerError;
use xlsynth_pir_compiler::expr::{Definition, Expr, Expr::*, Op::*, Program};

fn define<'a>(name: &'a str, parameters: &'a [&'a str], result: Expr<'a>) -> Definition<'a> {
    Definition {
        name,
        parameters,
        bindings: vec![],
        result,
    }
}

#[test]
fn ordered_bindings_and_shared_calls_outlive_the_tree() {
    let program = {
        let name = String::from("clamp");
        let mut clamp = define(
            &name,
            &["x", "limit"],
            Call(Select, vec![Var("below"), Var("sum"), Var("limit")]),
        );
        clamp.bindings = vec![
            ("sum", Call(Add, vec![Var("x"), Constant(1.)])),
            ("below", Call(Lt, vec![Var("sum"), Var("limit")])),
        ];
        Program::compile(&[clamp, define("zero", &[], Constant(-0.))]).unwrap()
    };
    let clamp = program.function("clamp").unwrap();
    assert_eq!(clamp.arity(), 2);
    assert_eq!(
        program.function_at(1).unwrap().eval(&[]).to_bits(),
        (-0.0_f64).to_bits()
    );
    assert!(program.function_at(2).is_none());
    assert!(program.function("missing").is_none());
    std::thread::scope(|scope| {
        for i in 0..4 {
            let program = &program;
            scope.spawn(move || {
                for j in 0..64 {
                    let args = [j as f64, i as f64 + 5.];
                    let expected = (args[0] + 1.).min(args[1]);
                    assert_eq!(clamp.eval(&args), expected);
                    assert_eq!(program.function_at(0).unwrap().eval(&args), expected);
                }
            });
        }
    });
}

#[test]
fn rounding_preserves_signed_zero_and_distinguishes_ties() {
    let defs = [("away", Round), ("even", Even), ("narrow", F32)]
        .map(|(name, op)| define(name, &["x"], Call(op, vec![Var("x")])));
    let program = Program::compile(&defs).unwrap();
    for x in [
        0.,
        0.5f64.next_down(),
        0.5,
        0.5f64.next_up(),
        1.5,
        2.5,
        16777217.,
        f64::MAX,
    ] {
        for x in [x, -x] {
            for (name, expected) in [
                ("away", x.round()),
                ("even", x.round_ties_even()),
                ("narrow", x as f32 as f64),
            ] {
                let actual = program.function(name).unwrap().eval(&[x]);
                assert_eq!(actual.to_bits(), expected.to_bits(), "{name}({x})");
            }
        }
    }
}

#[test]
fn only_explicit_fma_fuses_the_operations() {
    let fused = Call(Fma, vec![Var("x"), Var("y"), Constant(-1.)]);
    let product = Call(Mul, vec![Var("x"), Var("y")]);
    let split = Call(Sub, vec![product, Constant(1.)]);
    let program = Program::compile(&[
        define("fused", &["x", "y"], fused),
        define("split", &["x", "y"], split),
    ])
    .unwrap();
    let x = 1. + f64::EPSILON;
    let y = 1. - f64::EPSILON;
    assert_ne!(x.mul_add(y, -1.), x * y - 1.);
    assert_eq!(
        program.function("fused").unwrap().eval(&[x, y]),
        x.mul_add(y, -1.)
    );
    assert_eq!(program.function("split").unwrap().eval(&[x, y]), x * y - 1.);
}

#[test]
fn rejects_invalid_trees_and_names() {
    let deep = (0..64).fold(Var("x"), |arg, _| Call(Neg, vec![arg]));
    let wide = (0..12).fold(Var("x"), |arg, _| Call(Add, vec![arg.clone(), arg]));
    for bad in [
        deep,
        wide,
        Var("missing"),
        Constant(f64::INFINITY),
        Constant(f64::NAN),
        Call(Abs, vec![]),
        Call(Div, vec![Var("x")]),
        Call(Select, vec![Var("x"); 4]),
    ] {
        assert!(matches!(
            Program::compile(&[define("f", &["x"], bad)]),
            Err(CompilerError::InvalidArgument(_))
        ));
    }
    let f = || define("f", &["x"], Var("x"));
    assert!(Program::compile(&[]).is_err());
    assert!(Program::compile(&[f(), f()]).is_err());
    assert!(Program::compile(&[define("f", &["x", "x"], Var("x"))]).is_err());
    for bindings in [
        vec![("x", Constant(0.))],
        vec![("a", Var("b")), ("b", Var("x"))],
        vec![("a", Var("x")), ("a", Constant(1.))],
    ] {
        assert!(Program::compile(&[Definition { bindings, ..f() }]).is_err());
    }
}

#[test]
#[should_panic(expected = "wrong expression argument count")]
fn checks_arity_before_native_loads() {
    let program = Program::compile(&[define("f", &["x"], Var("x"))]).unwrap();
    program.function("f").unwrap().eval(&[]);
}
