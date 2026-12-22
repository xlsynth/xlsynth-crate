// SPDX-License-Identifier: Apache-2.0

use super::*;
use anyhow::Result;

mod layout;
mod readers;

const TECH: &str = r#"
VERSION 5.8 ;
UNITS DATABASE MICRONS 1000 ; END UNITS
MANUFACTURINGGRID 0.01 ;
SITE tile CLASS CORE ; SIZE 1 BY 2 ; SYMMETRY Y ; END tile
SITE tall CLASS CORE ; SIZE 1 BY 4 ; SYMMETRY X Y ; END tall
END LIBRARY"#;

const DEF: &str = r#"
VERSION 5.8 ;
DESIGN m ;
UNITS DISTANCE MICRONS 100 ;
DIEAREA ( -100 -100 ) ( 900 500 ) ;
ROW first tile 0 0 N DO 8 BY 1 STEP 100 0 ;
ROW last tile 0 200 FS DO 8 BY 1 STEP 100 0 ;
ROW over tall 0 0 N DO 8 BY 1 STEP 100 0 ;
PINS 2 ;
- a + NET a + DIRECTION INPUT + FIXED ( -100 100 ) E ;
- y + NET y + DIRECTION OUTPUT + LAYER wire ( -60 0 ) ( 70 30 ) + PLACED ( 900 300 ) S ;
END PINS
END DESIGN"#;

/// The second strength has the same width as the first, but a shifted pin.
/// All examples use an invented site and library with synthetic dimensions.
fn cells() -> String {
    let mut text = String::new();
    for (size, width, offset) in [(1, 1, 0.7), (2, 1, 0.5), (4, 2, 1.5)] {
        text.push_str(&format!(
            r#"
MACRO BUF{size}
  CLASS CORE ; SITE tile ; ORIGIN 0.1 0 ;
  SYMMETRY X Y ; SIZE {width} BY 2 ;
  PIN A PORT LAYER trace ; RECT 0 0.2 0.2 0.4 ; END END A
  PIN Y PORT LAYER trace ; RECT MASK 2 {offset} 1.4 {} 1.6 ; END END Y
END BUF{size}
"#,
            offset + 0.2
        ));
    }
    text
}

/// Leave one site available beside a fixed buffer.
fn restricted_floorplan() -> String {
    DEF.replace(
        "END DESIGN",
        r#"
COMPONENTS 3 ;
- l BUF1 + FIXED ( 0 0 ) N ;
- r ignored + UNPLACED ;
- keep BUF1 + FIXED ( 300 0 ) N + HALO 100 0 100 0 ;
END COMPONENTS
BLOCKAGES 2 ;
- PLACEMENT RECT ( 500 0 ) ( 800 200 ) ;
- PLACEMENT RECT ( 0 200 ) ( 800 400 ) ;
END BLOCKAGES
END DESIGN"#,
    )
}

fn wire_config(capacitance_ff_per_um: f64) -> PhysicalConfig {
    PhysicalConfig {
        capacitance_ff_per_um,
    }
}

/// Read the synthetic library with the supplied wire estimate.
fn inputs(def: &str, ff_per_um: f64) -> Result<PhysicalInputs> {
    PhysicalInputs::parse(def, TECH, &[&cells()], wire_config(ff_per_um))
}
