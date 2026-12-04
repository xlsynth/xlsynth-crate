// SPDX-License-Identifier: Apache-2.0

//! Compare whole import graphs containing concrete DSLX structs and aliases.

use crate::eval::expr_eval::{bx_source, dslx_source};
use crate::imported_type_graph::TypeGraph;

/// Generate two modules with same-named, identically laid out declarations.
/// A third module exposes their original identities through public aliases,
/// private fields, arrays and tuples.
fn generate(data: &[u8]) -> TypeGraph {
    let byte = |i| data.get(i).copied().unwrap_or(0);
    let case = byte(0) % 18;
    let flags = byte(1);
    let width = byte(2) % 130;
    let size = byte(3) % 5;
    let count = usize::from(byte(4) % 5);
    let mut fields = Vec::new();
    for i in 0..count {
        let choice = byte(5 + i);
        let sign = if choice & 8 == 0 { "u" } else { "s" };
        let word = format!("{sign}N[u32:{width}]");
        let ty = match choice % 6 {
            0 => word,
            1 => format!("{word}[{size}]"),
            2 => format!("({word}, bool)"),
            3 => format!("(Word, {word})[{size}]"),
            4 => "()".into(),
            _ => "Word".into(),
        };
        fields.push(format!(
            "field_{}: {ty}",
            (i + usize::from(flags >> 4)) % count
        ));
    }
    let fields = fields.join(", ");
    let packet = |public| {
        format!(
            "type Word = u9; {}struct Packet {{ {fields} }}\npub type Export = Packet;\n",
            if public { "pub " } else { "" }
        )
    };
    let left_public = flags & 1 != 0 && case != 11;
    let mut left = packet(left_public);
    let mut right = format!(
        "import struct_left as first;\n{}pub type Relay = first::Export;\n",
        packet(flags & 2 != 0)
    );
    // A qualified user declaration can have the name of a DSLX implicit type.
    let io_field = if flags & 128 != 0 {
        right.push_str("pub struct Source { port: u8 }\n");
        ", port_source: right::Source"
    } else {
        ""
    };
    let items = match flags >> 2 & 3 {
        0 => format!("First[{size}]"),
        1 => "(First, Second)".into(),
        2 => format!("(First, Second[{size}])"),
        _ => format!("(First, Second)[{size}]"),
    };
    let private = if flags & 16 == 0 { "First" } else { "Forward" };
    let mut facade = format!(
        r#"import struct_left as left;
import struct_right as right;
pub type First = left::Export;
pub type Second = right::Export;
pub type Forward = right::Relay;
struct Holder {{ record: {private} }}
pub type Items = {items};
pub struct Frame {{ holder: Holder, entries: Items, peer: Second{io_field} }}
"#
    );
    match case {
        9 => right.push_str("struct Unused { field: Missing }\n"),
        10 => right.push_str("struct Early { field: Later } struct Later { flag: bool }\n"),
        11 => right.push_str("struct Unused { field: first::Packet }\n"),
        12 => facade.push_str("struct Unused { field: left::Missing }\n"),
        13 => left.push_str("struct Word { payload: u8 }\n"),
        14 => facade.push_str("type Earlier = Later; struct Later { payload: bool }\n"),
        15 => right.push_str("struct Unused { field: Word, lost: }\n"),
        16 => facade
            .push_str("struct Unused { field: future::Export } import struct_right as future;\n"),
        _ => { /* These samples exercise the checked consumer's signature or body. */ }
    }
    let consumer = |prefix: &str, wrapper: fn(&str, &str, &str) -> String| {
        let get = |ty| format!("{prefix}{ty}");
        let params = format!(
            "frame: {}, a: {}, b: {}, forwarded: {}",
            get("Frame"),
            get("First"),
            get("Second"),
            get("Forward")
        );
        let (result, body) = match case {
            1 => ("First", "forwarded"),
            2 => ("Forward", "frame.holder.record"),
            3 => ("Second", "frame.peer"),
            4 => ("Items", "frame.entries"),
            5 => ("Forward", "a"),
            6 => ("Second", "forwarded"),
            7 => ("First", "b"),
            8 => ("First", "frame.holder.missing"),
            17 => ("Items", "frame.holder"),
            _ => ("Frame", "frame"),
        };
        wrapper(&params, &get(result), body)
    };
    let (bx_use, prefix) = if flags & 32 != 0 {
        (
            "use struct_facade::{Frame, First, Second, Forward, Items};",
            "",
        )
    } else {
        ("use struct_facade;", "struct_facade::")
    };
    let mut public_structs = vec!["struct_facade::Frame"];
    if left_public {
        public_structs.push("struct_left::Packet");
    }
    if flags & 2 != 0 {
        public_structs.push("struct_right::Packet");
    }
    if flags & 128 != 0 {
        public_structs.push("struct_right::Source");
    }
    TypeGraph {
        modules: [
            ("struct_left", left),
            ("struct_right", right),
            ("struct_facade", facade),
        ],
        bx: format!("{bx_use}\n{}", consumer(prefix, bx_source)),
        dslx: format!(
            "import struct_facade;\n{}",
            consumer("struct_facade::", dslx_source)
        ),
        valid: case < 6,
        require_rust: true,
        public_structs,
    }
}

/// Check native-free acceptance, exported identities, and nested field layouts.
pub fn check_imported_struct_layouts(data: &[u8]) -> Result<(), String> {
    generate(data).check()
}

#[cfg(test)]
mod tests {
    use super::check_imported_struct_layouts;

    #[test]
    fn compare_concrete_struct_graphs() -> Result<(), String> {
        for case in 0..18 {
            for flags in [0, 3, 5, 10, 15, 32, 49, 131] {
                check_imported_struct_layouts(&[case, flags, 129, 3, 4, 9, 2, 11, 4])?;
            }
        }
        check_imported_struct_layouts(&[])
    }
}
