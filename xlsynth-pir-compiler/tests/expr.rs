// SPDX-License-Identifier: Apache-2.0

use xlsynth_pir_compiler::CompilerError;
use xlsynth_pir_compiler::expr::Program;

#[test]
fn callable_outlives_its_source() {
    let f = {
        let param = String::from("distance");
        let body = format!("{param} / speed");
        xlsynth_pir_compiler::expr::compile([param.as_str(), "speed"], &body).unwrap()
    };
    assert_eq!(f([24., 4.]), 6.);
    assert_eq!(f([9., 3.]), 3.);
}

#[test]
fn ordered_and_named_calls_can_share_code_across_threads() {
    let program = Program::compile(&[
        (
            "scaled",
            &["x", "y"],
            "let t = x*x; let d = y - 1.; min(t, d) + max(t, d)*.5",
        ),
        ("constant", &[], "-1.25e-1 * 2E+2 + 1"),
    ])
    .unwrap();
    let scaled = program.function("scaled").unwrap();
    assert_eq!(scaled.arity(), 2);
    assert_eq!(program.function_at(1).unwrap().eval(&[]), -24.);
    assert!(program.function_at(2).is_none());
    assert!(program.function("other").is_none());
    std::thread::scope(|scope| {
        for i in 0..4 {
            let program = &program;
            scope.spawn(move || {
                for j in 0..256 {
                    let x = i as f64;
                    let y = j as f64;
                    let want = (x * x).min(y - 1.) + (x * x).max(y - 1.) * 0.5;
                    assert_eq!(scaled.eval(&[x, y]), want);
                    assert_eq!(program.function_at(0).unwrap().eval(&[x, y]), want);
                }
            });
        }
    });
}

#[test]
fn arithmetic_and_comparisons() {
    let program = Program::compile(&[
        (
            "a",
            &["x", "y"],
            "select(x < y, -(x + 1) * 2 / y, 1 / x / y)",
        ),
        (
            "b",
            &["x", "y"],
            "(x <= y) + (x >= y)*2 + (x > y)*4 + (x == y)*8 + (x != y)*16",
        ),
        ("c", &["x"], "abs(x) + floor(x) - ceil(x)"),
    ])
    .unwrap();
    let a = program.function("a").unwrap();
    let b = program.function("b").unwrap();
    assert_eq!(a.eval(&[2., 4.]), -1.5);
    assert_eq!(a.eval(&[4., 2.]), 0.125);
    assert_eq!(b.eval(&[1., 2.]), 17.);
    assert_eq!(b.eval(&[2., 1.]), 22.);
    assert_eq!(b.eval(&[2., 2.]), 11.);
    assert_eq!(program.function("c").unwrap().eval(&[-2.75]), 1.75);
}

#[test]
fn numeric_rounding_and_explicit_fusion() {
    let program = Program::compile(&[
        ("away", &["x"], "round(x)"),
        ("even", &["x"], "even(x)"),
        ("narrow", &["x"], "f32(x)"),
        ("fused", &["x", "y"], "fma(x,y,-1)"),
        ("split", &["x", "y"], "x*y-1"),
    ])
    .unwrap();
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
            for (name, want) in [
                ("away", x.round()),
                ("even", x.round_ties_even()),
                ("narrow", x as f32 as f64),
            ] {
                assert_eq!(
                    program.function(name).unwrap().eval(&[x]).to_bits(),
                    want.to_bits(),
                    "{name}({x})"
                );
            }
        }
    }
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
fn rejects_malformed_and_unbounded_input() {
    for bad in [
        "",
        "(",
        "x+",
        "x;",
        "x y",
        "1..2",
        "1e999",
        "1e-",
        "unknown(x)",
        "abs(x,x)",
        "let t = 1 x",
        "let t = t; x",
        "let x = 2; x",
        "let 3 = 2; x",
        "é",
        &format!("{}x", "-".repeat(128)),
        &"1+".repeat(4097),
        &"0".repeat(65537),
    ] {
        assert!(
            matches!(
                Program::compile(&[("fn", &["x"], bad)]),
                Err(CompilerError::InvalidArgument(_))
            ),
            "{bad}"
        );
    }
    assert!(Program::compile(&[("s", &[], "0"), ("s", &[], "1")]).is_err());
    for bad in [&["x", "x"], &["x", "let"], &["x", "0"]] {
        assert!(Program::compile(&[("f", bad, "x")]).is_err());
    }
}

#[test]
#[should_panic(expected = "wrong expression argument count")]
fn argument_slice_is_checked_before_native_loads() {
    let program = Program::compile(&[("f", &["x"], "x")]).unwrap();
    program.function("f").unwrap().eval(&[]);
}
