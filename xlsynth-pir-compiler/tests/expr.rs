// SPDX-License-Identifier: Apache-2.0

use xlsynth_pir_compiler::CompilerError;
use xlsynth_pir_compiler::expr::{Expr, Expr::*, FunctionDef, FunctionLib, Op::*};

/// Build a function without local bindings for expression tests.
fn define<'a>(name: &'a str, parameters: &'a [&'a str], result: Expr<'a>) -> FunctionDef<'a> {
    FunctionDef {
        name,
        parameters,
        bindings: vec![],
        result,
    }
}

#[test]
fn ordered_bindings_and_shared_calls_outlive_the_tree() {
    let lib = {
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
        FunctionLib::compile(&[clamp, define("zero", &[], Constant(-0.))]).unwrap()
    };
    let clamp = lib.function("clamp").unwrap();
    assert_eq!(clamp.arity(), 2);
    assert_eq!(
        lib.function_at(1).unwrap().eval(&[]).to_bits(),
        (-0.0_f64).to_bits()
    );
    assert!(lib.function_at(2).is_none());
    assert!(lib.function("missing").is_none());
    std::thread::scope(|scope| {
        for i in 0..4 {
            let lib = &lib;
            scope.spawn(move || {
                for j in 0..64 {
                    let args = [j as f64, i as f64 + 5.];
                    let expected = (args[0] + 1.).min(args[1]);
                    assert_eq!(clamp.eval(&args), expected);
                    assert_eq!(lib.function_at(0).unwrap().eval(&args), expected);
                }
            });
        }
    });
}

#[test]
fn rounding_preserves_signed_zero_and_distinguishes_ties() {
    let defs = [
        ("away", RoundTiesAway),
        ("even", RoundTiesEven),
        ("narrow", RoundToF32),
    ]
    .map(|(name, op)| define(name, &["x"], Call(op, vec![Var("x")])));
    let lib = FunctionLib::compile(&defs).unwrap();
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
                let actual = lib.function(name).unwrap().eval(&[x]);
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
    let lib = FunctionLib::compile(&[
        define("fused", &["x", "y"], fused),
        define("split", &["x", "y"], split),
    ])
    .unwrap();
    let x = 1. + f64::EPSILON;
    let y = 1. - f64::EPSILON;
    assert_ne!(x.mul_add(y, -1.), x * y - 1.);
    assert_eq!(
        lib.function("fused").unwrap().eval(&[x, y]),
        x.mul_add(y, -1.)
    );
    assert_eq!(lib.function("split").unwrap().eval(&[x, y]), x * y - 1.);
}

#[test]
fn variables_are_local_to_each_function() {
    for name in ["f", "x", "delta"] {
        let mut f = define("f", &["x"], Var("delta"));
        f.bindings.push(("delta", Var("x")));
        let g = define("g", &[], Var(name));
        assert!(matches!(
            FunctionLib::compile(&[f, g]),
            Err(CompilerError::InvalidArgument(_))
        ));
    }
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
            FunctionLib::compile(&[define("f", &["x"], bad)]),
            Err(CompilerError::InvalidArgument(_))
        ));
    }
    let f = || define("f", &["x"], Var("x"));
    assert!(FunctionLib::compile(&[]).is_err());
    assert!(FunctionLib::compile(&[f(), f()]).is_err());
    assert!(FunctionLib::compile(&[define("f", &["x", "x"], Var("x"))]).is_err());
    for bindings in [
        vec![("x", Constant(0.))],
        vec![("a", Var("b")), ("b", Var("x"))],
        vec![("a", Var("x")), ("a", Constant(1.))],
    ] {
        assert!(FunctionLib::compile(&[FunctionDef { bindings, ..f() }]).is_err());
    }
}

#[test]
#[should_panic(expected = "wrong expression argument count")]
fn checks_arity_before_native_loads() {
    let lib = FunctionLib::compile(&[define("f", &["x"], Var("x"))]).unwrap();
    lib.function("f").unwrap().eval(&[]);
}
