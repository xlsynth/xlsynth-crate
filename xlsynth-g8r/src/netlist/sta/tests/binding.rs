// SPDX-License-Identifier: Apache-2.0

//! Observable STA behavior at the boundary between netlist binding and timing.

use super::*;
use crate::netlist::resize::tests::{library, with_complementary_outputs};

#[test]
fn output_loads_count_distinct_bits_before_following_assigns() -> Result<()> {
    let lib = library()?;
    let options = StaOptions {
        primary_input_transition: 0.0,
        module_output_load: 1.0,
        wire_load: WireLoadModel {
            constant_capacitance: 0.25,
            capacitance_per_sink: 0.5,
        },
    };
    // BUF1 delay is 1 + 2 * load. Both AND1 inputs load n through the
    // aliases (0.4 rising, 0.3 falling), plus 1.25 wire load for two sinks.
    // Only the number of external loads changes, from two to one.
    for (link, rise, fall) in [("assign z = y;", 8.3, 8.1), ("tran(y, z);", 6.3, 6.1)] {
        let (module, nets, interner) = parse_single_module(&format!(
            "module m(input a, output y, output z);
                 wire n, unused;
                 BUF1 driver(.A(a), .Y(n));
                 assign y = n;
                 {link}
                 AND1 sink(.A(z), .B(z), .Y(unused));
             endmodule"
        ));
        let report = analyze_combinational_max_arrival(&module, &nets, &interner, &lib, options)?;
        let driver = report
            .timing_for_net(find_net_index(&nets, &interner, "n"))
            .unwrap();
        assert_close(driver.rise.arrival, rise);
        assert_close(driver.fall.arrival, fall);
        assert_close(report.worst_output_arrival, rise);
    }
    Ok(())
}

#[test]
fn assign_drivers_conflict_on_the_destination_bit() {
    let lib = scalar_inv_library();
    for (wiring, diagnostic) in [
        (
            "assign y = a; INV i(.A(a), .Y(y));",
            "net bit 'y' has 2 drivers",
        ),
        (
            "assign y = 1'b0; INV i(.A(a), .Y(y));",
            "net bit 'y' has 2 drivers",
        ),
        (
            "assign y = 1'bx; assign y = a;",
            "net bit 'y' has multiple continuous assign drivers",
        ),
        (
            "assign a = 1'b1; assign y = a;",
            "module input bit 'a' also has an internal driver",
        ),
    ] {
        let (module, nets, interner) =
            parse_single_module(&format!("module m(input a, output y); {wiring} endmodule"));
        let error = analyze_combinational_max_arrival(
            &module,
            &nets,
            &interner,
            &lib,
            StaOptions::default(),
        )
        .unwrap_err();
        assert!(
            error.to_string().starts_with(diagnostic),
            "{wiring}: {error}"
        );
    }
}

#[test]
fn unsupported_assign_matters_only_if_its_alias_is_live() -> Result<()> {
    let lib = scalar_inv_library();
    let analyze = |input| {
        let (module, nets, interner) = parse_single_module(&format!(
            "module m(input a, input b, output y);
                 wire n, link;
                 assign n = a & b;
                 assign link = n;
                 INV i(.A({input}), .Y(y));
             endmodule"
        ));
        analyze_combinational_max_arrival(&module, &nets, &interner, &lib, StaOptions::default())
    };
    assert_close(analyze("a")?.worst_output_arrival, 3.0);
    let error = analyze("link").unwrap_err();
    assert!(
        error
            .to_string()
            .contains("unsupported assign to 'n' drives live bit(s): n"),
        "{error}"
    );
    Ok(())
}

#[test]
fn open_register_output_is_still_a_pin_binding() -> Result<()> {
    let lib = with_complementary_outputs(library()?)?;
    let analyze = |extra| {
        let (module, nets, interner) = parse_single_module(&format!(
            "module m(input clk, input d, output q);
                 DFF1 ff(.CLK(clk), .D(d), .Q(q){extra});
             endmodule"
        ));
        analyze_register_boundary_max_arrival(
            &module,
            &nets,
            &interner,
            &lib,
            StaOptions::default(),
            false,
            &[0],
        )
    };
    assert_eq!(analyze(", .QN()")?, analyze("")?);
    let duplicate = analyze(", .QN(), .QN()").unwrap_err();
    assert!(
        duplicate
            .to_string()
            .contains("connects pin 'QN' more than once"),
        "{duplicate}"
    );
    let literal = analyze(", .QN(1'b0)").unwrap_err();
    assert!(
        literal
            .to_string()
            .contains("output pin 'DFF1.QN' uses unsupported literal"),
        "{literal}"
    );
    Ok(())
}

#[test]
fn floating_output_alias_depends_on_the_analysis_mode() -> Result<()> {
    let lib = scalar_inv_library();
    let (module, nets, interner) = parse_single_module(
        "module m(input a, output y, output z);
             wire n;
             assign y = n;
             INV i(.A(a), .Y(z));
         endmodule",
    );
    let options = StaOptions::default();
    let error =
        analyze_combinational_max_arrival(&module, &nets, &interner, &lib, options).unwrap_err();
    assert!(
        error.to_string().contains("net bit 'n' is undriven"),
        "{error}"
    );
    let report =
        analyze_register_boundary_max_arrival(&module, &nets, &interner, &lib, options, true, &[])?;
    assert_eq!(
        report.timing_for_net(find_net_index(&nets, &interner, "y")),
        None
    );
    assert_close(report.worst_output_arrival, 3.0);
    Ok(())
}
