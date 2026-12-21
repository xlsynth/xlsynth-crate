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
      if a { u8:1 }
      else if b { u8:2 }
      else { u8:3 },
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

#[test]
fn simple_chains_and_statement_bodies() -> Result<(), String> {
    check(
        "fn choose(a:bool,b:bool)->u8{let x=if a{u8:1}else if b{u8:2}else{u8:0};if a{let y=x+x;y}else if b{x}else{u8:0}}",
        r#"fn choose(a: bool, b: bool) -> u8 {
  let x =
      if a { u8:1 }
      else if b { u8:2 }
      else { u8:0 };
  if a {
    let y = x + x;
    y
  } else if b {
    x
  } else {
    u8:0
  }
}
"#,
    )
}

#[test]
fn nested_decisions_and_comments_stay_expanded() -> Result<(), String> {
    check(
        "fn choose(a:bool,b:bool)->u8{if a{if b{u8:1}else{u8:0}}else if b{u8:2}else{u8:3}}",
        r#"fn choose(a: bool, b: bool) -> u8 {
  if a {
    if b { u8:1 } else { u8:0 }
  } else if b {
    u8:2
  } else {
    u8:3
  }
}
"#,
    )?;
    check(
        "fn f(a:bool,b:bool)->bool{if a{true}else if b{\n// Fallback.\nfalse}else{a}}",
        r#"fn f(a: bool, b: bool) -> bool {
  if a {
    true
  } else if b {
    // Fallback.
    false
  } else {
    a
  }
}
"#,
    )
}

#[test]
fn break_inside_a_large_boolean_group() -> Result<(), String> {
    check(
        "fn ready(valid:bool)->bool{valid&&(can_accept_request(primary_queue,request_id)||(retry_enabled&&can_accept_request(retry_queue,request_id)))}",
        r#"fn ready(valid: bool) -> bool {
  valid && (
    can_accept_request(primary_queue, request_id)
    || (retry_enabled && can_accept_request(retry_queue, request_id))
  )
}
"#,
    )
}

#[test]
fn map_wrapper_and_single_expression_body() -> Result<(), String> {
    check(
        "fn total(xs:u8[4][4])->u8{sum(unroll_map! row in xs{let ys=sum(unroll_map! x in row{x+u8:1});ys})}",
        r#"fn total(xs: u8[4][4]) -> u8 {
  sum(unroll_map! row in xs {
    let ys = sum(unroll_map! x in row { x + u8:1 });
    ys
  })
}
"#,
    )
}

#[test]
fn trailing_commas_request_multiline_lists_except_singleton_tuples() -> Result<(), String> {
    check(
        "block b(clk,rst,x:u8,)->(u8,){(f(x,),)}",
        r#"block b(
  clk, rst,
  x: u8,
) -> (u8,) {
  (
    f(
      x,
    ),
  )
}
"#,
    )
}

#[test]
fn one_long_result_expands_the_whole_chain() -> Result<(), String> {
    check(
        "fn f(a:bool,b:bool)->u8{let y=if a{u8:0}else if b{combine(first_operand,second_operand,third_operand,fourth_operand,fifth_operand)}else{u8:1};y}",
        r#"fn f(a: bool, b: bool) -> u8 {
  let y = if a {
    u8:0
  } else if b {
    combine(first_operand, second_operand, third_operand, fourth_operand, fifth_operand)
  } else {
    u8:1
  };
  y
}
"#,
    )
}

#[test]
fn quickcheck_statement_and_trailing_property() -> Result<(), String> {
    check(
        "#[quickcheck] block prop(a:bool,b:bool)->bool{if a{assert_eq(a,b);}if a{b}else{true}}",
        r#"#[quickcheck]
block prop(a: bool, b: bool) -> bool {
  if a {
    assert_eq(a, b);
  }
  if a { b } else { true }
}
"#,
    )
}

#[test]
fn conditional_in_the_condition_has_its_own_branches() -> Result<(), String> {
    check(
        "fn choose(a:bool,b:bool)->bool{if if a{b}else{false}{a}else{b}}",
        r#"fn choose(a: bool, b: bool) -> bool {
  if if a { b } else { false } {
    a
  } else {
    b
  }
}
"#,
    )
}

#[test]
fn const_chain_and_block_output_share_the_same_layout() -> Result<(), String> {
    check(
        "fn f(a:bool,b:bool)->bool{let (x,)=(b,);const if a{x}else if b{a}else{false}}
block pick(clk,a:bool,b:bool)->bool{if a{b}else if b{a}else{false}}",
        r#"fn f(a: bool, b: bool) -> bool {
  let (x,) = (b,);
  const if a { x }
  else if b { a }
  else { false }
}

block pick(clk, a: bool, b: bool) -> bool {
  if a { b }
  else if b { a }
  else { false }
}
"#,
    )
}

#[test]
fn final_semicolon_counts_toward_the_line_limit() -> Result<(), String> {
    let name = "x".repeat(65);
    let line = format!("  let y = if a {{ {name} }} else {{ false }};");
    assert_eq!(line.len(), 100);
    check(
        &format!("fn f(a:bool)->bool{{let y=if a{{{name}}}else{{false}};y}}"),
        &format!("fn f(a: bool) -> bool {{\n{line}\n  y\n}}\n"),
    )?;
    check(
        &format!("fn f(a:bool)->bool{{let y=if a{{{name}x}}else{{false}};y}}"),
        &format!(
            r#"fn f(a: bool) -> bool {{
  let y = if a {{
    {name}x
  }} else {{
    false
  }};
  y
}}
"#
        ),
    )
}

#[test]
fn multiline_field_interrupts_alignment() -> Result<(), String> {
    check(
        "fn tags(x:bool,y:bool)->Flags{Flags{a:x&&y,ok:y,control:if x{true}else if y{false}else{true},b:x,all:x||y,}}",
        r#"fn tags(x: bool, y: bool) -> Flags {
  Flags {
    a:  x && y,
    ok: y,
    control:
        if x { true }
        else if y { false }
        else { true },
    b:   x,
    all: x || y,
  }
}
"#,
    )
}

#[test]
fn port_group_accounts_for_a_tuple_return_type() -> Result<(), String> {
    check(
        "fn route(current:State,rst:bool,other_value:State)->(RequestForThePrimaryOutput,RequestForTheSecondaryOutput){(current,other_value)}",
        r#"fn route(
  current: State,
  rst: bool,
  other_value: State
) -> (RequestForThePrimaryOutput, RequestForTheSecondaryOutput) {
  (current, other_value)
}
"#,
    )
}
