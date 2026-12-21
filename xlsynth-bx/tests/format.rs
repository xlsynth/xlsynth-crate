// SPDX-License-Identifier: Apache-2.0

use xlsynth_bx::format_module;

fn check(source: &str, expected: &str) -> Result<(), String> {
    let formatted = format_module(source)?;
    assert_eq!(formatted, expected);
    assert_eq!(format_module(&formatted)?, formatted);
    Ok(())
}

#[test]
fn fields_comments_and_sections() -> Result<(), String> {
    check(
        r#"//! Pixel interface
use bus::{Pixel,Tag};
/// One sample.
struct Sample{
/// Intensity.
value:u8, tag:Tag, // transaction

// Status
valid:bool,}
struct Pair{left:Sample,right:Sample}"#,
        r#"//! Pixel interface
use bus::{Pixel, Tag};

/// One sample.
struct Sample {
  /// Intensity.
  value: u8,
  tag: Tag, // transaction

  // Status
  valid: bool,
}

struct Pair {
  left: Sample,
  right: Sample
}
"#,
    )
}

#[test]
fn syntax_and_timing() -> Result<(), String> {
    check(
        "block tap<N:u32={8}>(clk,x:bits[N]@0,en:bool@0)->bits[N]@1{reg q:bits[N];if en{q:=x;}q}",
        r#"block tap<N: u32 = {8}>(clk, x: bits[N] @0, en: bool @0) -> bits[N] @1 {
  reg q: bits[N];
  if en {
    q := x;
  }
  q
}
"#,
    )
}

#[test]
fn comparisons_shifts_and_literal_colons() -> Result<(), String> {
    check(
        "fn f(x:u8)->u8{let y=if x<u8:4{x>>u32:1}else{x};y[u32:0 +: u4] as u8}",
        r#"fn f(x: u8) -> u8 {
  let y = if x < u8:4 { x >> u32:1 } else { x };
  y[u32:0 +: u4] as u8
}
"#,
    )
}

#[test]
fn priority_and_match() -> Result<(), String> {
    check(
        "fn f(sel:bool,a:bool,b:bool)->u8{match sel{true=>if a{u8:1}else if b{u8:2}else{u8:3},false=>u8:0,}}",
        r#"fn f(sel: bool, a: bool, b: bool) -> u8 {
  match sel {
    true =>
      if a {
        u8:1
      } else if b {
        u8:2
      } else {
        u8:3
      },
    false => u8:0,
  }
}
"#,
    )
}

#[test]
fn keeps_spelling_and_punctuation() -> Result<(), String> {
    check(
        "struct Box<N:u32>{v:bits[N],} fn f(x:u8)->(u8,){let b=zero!<Box<8>>();let c=Box<8>{v:x,..b};(c.v,)}",
        r#"struct Box<N: u32> {
  v: bits[N],
}

fn f(x: u8) -> (u8,) {
  let b = zero!<Box<8>>();
  let c = Box<8> { v: x, ..b };
  (c.v,)
}
"#,
    )
}

#[test]
fn strings_and_comments_are_opaque() -> Result<(), String> {
    check(
        "/* { */\r\nfn f()->u8[4]{\"// }\"} // π\r\n",
        "/* { */\nfn f() -> u8[4] {\n  \"// }\"\n} // π\n",
    )?;
    check(" // only\n\n\n// comments", "// only\n\n// comments\n")?;
    check("  \n", "")
}

#[test]
fn malformed_input() {
    for source in ["struct Foo{", "/* never closed", "fn bad() -> u8 { x + }"] {
        assert!(format_module(source).is_err(), "{source}");
    }
}

#[test]
fn guarded_write_precedes_a_tuple_result() -> Result<(), String> {
    check(
        "block capture(clk,x:u8)->(u8,u8){reg q:u8;if x>0&&x<7{q:=x;}(x,q)}",
        r#"block capture(clk, x: u8) -> (u8, u8) {
  reg q: u8;
  if x > 0 && x < 7 {
    q := x;
  }
  (x, q)
}
"#,
    )
}

#[test]
fn nested_angles_keep_their_lexical_boundaries() -> Result<(), String> {
    check(
        "struct Box<N:u32>{v:bits[N]} fn f()->Box<8>{let a=zero!<Box<8> >(); let b=zero!<Box<8>>();b}",
        r#"struct Box<N: u32> {
  v: bits[N]
}

fn f() -> Box<8> {
  let a = zero!<Box<8> >();
  let b = zero!<Box<8>>();
  b
}
"#,
    )?;
    let name = "x".repeat(80);
    check(
        &format!("struct Box<N:u32>{{v:bits[N]}} fn f()->(){{let {name}=zero!<Box<8>>();()}}"),
        &format!(
            r#"struct Box<N: u32> {{
  v: bits[N]
}}

fn f() -> () {{
  let {name} = zero!<
    Box<8>>();
  ()
}}
"#
        ),
    )
}

#[test]
fn preserve_test_steps_and_call_groups() -> Result<(), String> {
    check(
        r#"#[test] block steps(){let x=f(true,false,
false,true);tick!();

assert!(x);}"#,
        r#"#[test]
block steps() {
  let x = f(
    true, false,
    false, true
  );
  tick!();

  assert!(x);
}
"#,
    )
}

#[test]
fn limit_alignment_to_short_runs() -> Result<(), String> {
    check(
        r#"struct Flags{a:bool,done:bool,ok:bool,overflow:bool}
fn f(x:bool)->Flags{Flags{
a:x,
done:!x,

ok:x,
overflow:!x,
}}"#,
        r#"struct Flags {
  a: bool,
  done: bool,
  ok: bool,
  overflow: bool
}

fn f(x: bool) -> Flags {
  Flags {
    a:    x,
    done: !x,

    ok: x,
    overflow: !x,
  }
}
"#,
    )
}
