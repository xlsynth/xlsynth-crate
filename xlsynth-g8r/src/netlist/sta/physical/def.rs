// SPDX-License-Identifier: Apache-2.0

//! Read fixed locations and placement constraints from a floorplan DEF.
//! The mapped graph supplies movable instances and connectivity.

use super::tokens::Tokens;
use anyhow::{Context, Result, bail, ensure};
use std::collections::BTreeMap;

/// Coordinates are signed DEF database units. The upper bounds are exclusive.
pub(super) type BoxDbu = [i64; 4];

/// Axis-preserving orientations of standard cells in horizontal rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Orient {
    N,
    S,
    Fn,
    Fs,
}

impl Orient {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "N" => Self::N,
            "S" => Self::S,
            "FN" => Self::Fn,
            "FS" => Self::Fs,
            _ => bail!("unsupported horizontal row orientation {s}"),
        })
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::N => "N",
            Self::S => "S",
            Self::Fn => "FN",
            Self::Fs => "FS",
        }
    }

    pub fn flip_x(self) -> bool {
        matches!(self, Self::Fn | Self::S)
    }
    pub fn flip_y(self) -> bool {
        matches!(self, Self::Fs | Self::S)
    }

    /// Reflect coordinates around the horizontal center of the footprint.
    pub fn mirrored(self) -> Self {
        match self {
            Self::N => Self::Fn,
            Self::S => Self::Fs,
            Self::Fn => Self::N,
            Self::Fs => Self::S,
        }
    }
}

/// DEF ROW array prior to expanding site repetitions.
#[derive(Debug)]
pub(super) struct Row {
    pub site: String,
    pub origin: [i64; 2],
    pub orient: Orient,
    pub count: [i64; 2],
    pub step: [i64; 2],
}

impl Row {
    /// Read a single site or a repeated row, retaining the declared pitch.
    fn parse(tokens: &mut Tokens) -> Result<Self> {
        let _name = tokens.take()?;
        let site = tokens.take()?.to_owned();
        let origin = [coord(tokens.take()?)?, coord(tokens.take()?)?];
        let orient = Orient::parse(tokens.take()?)?;
        let mut count = [1, 1];
        let mut step = [0, 0];
        if tokens.eat("DO")? {
            count[0] = coord(tokens.take()?)?;
            tokens.expect("BY")?;
            count[1] = coord(tokens.take()?)?;
            if tokens.eat("STEP")? {
                step = [coord(tokens.take()?)?, coord(tokens.take()?)?];
            }
        }
        ensure!(
            count.iter().all(|&n| n > 0) && step.iter().all(|&n| n >= 0),
            "invalid ROW repetitions for {site}"
        );
        tokens.expect(";")?;
        Ok(Self {
            site,
            origin,
            orient,
            count,
            step,
        })
    }
}

/// A fixed footprint may occupy sites without being in the logic netlist.
#[derive(Debug)]
pub(super) struct Fixed {
    pub master: String,
    pub at: [i64; 2],
    pub orient: String,
    pub halo: BoxDbu,
}

/// Physical anchors, usable rows and hard exclusions for one mapped top.
#[derive(Default, Debug)]
pub(super) struct Floorplan {
    pub design: String,
    pub units: i64,
    pub die: BoxDbu,
    pub rows: Vec<Row>,
    pub ports: BTreeMap<String, [i64; 2]>,
    pub fixed: BTreeMap<String, Fixed>,
    pub blocked: Vec<BoxDbu>,
}

/// Keep arithmetic well inside i64 even when expanding a DEF array.
fn coord(text: &str) -> Result<i64> {
    text.parse::<i32>()
        .map(i64::from)
        .with_context(|| format!("invalid DEF coordinate {text}"))
}

/// Read two corners, also used for a hard blockage.
fn rect(s: &[&str]) -> Result<BoxDbu> {
    let ["(", x, y, ")", "(", u, v, ")"] = s else {
        bail!("expected two corners of a DEF rectangle")
    };
    let r = [coord(x)?, coord(y)?, coord(u)?, coord(v)?];
    ensure!(r[0] < r[2] && r[1] < r[3], "invalid DEF rectangle {r:?}");
    Ok(r)
}

/// Resolve DEF escapes and the bus delimiters used for indexed port bits.
fn name(raw: &str, bus: [char; 2]) -> String {
    let mut s = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            s.push(chars.next().unwrap_or('\\'));
        } else if c == bus[0] {
            s.push('[');
        } else if c == bus[1] {
            s.push(']');
        } else {
            s.push(c);
        }
    }
    s
}

/// Read a location attribute, ignoring the bounds of the pin shapes.
fn anchor<'a>(s: &[&'a str]) -> Result<([i64; 2], &'a str)> {
    let ["(", x, y, ")", o, ..] = s else {
        bail!("missing placement coordinates and orientation")
    };
    ensure!(
        matches!(*o, "N" | "S" | "E" | "W" | "FN" | "FS" | "FE" | "FW"),
        "unknown orientation {o}"
    );
    Ok(([coord(x)?, coord(y)?], o))
}

impl Floorplan {
    /// Parse the small supported subset and reject unmodeled placement
    /// restrictions. Assignments and placement are checked at graph binding.
    pub fn parse(text: &str) -> Result<Self> {
        let mut fp = Self::default();
        let mut bus = ['[', ']'];
        let mut tokens = Tokens::new(text);
        while !tokens.eat("END")? {
            let keyword = tokens.take()?;
            match keyword {
                "BUSBITCHARS" => {
                    let mut chars = tokens.take()?.trim_matches('"').chars();
                    let (Some(open), Some(close), None) =
                        (chars.next(), chars.next(), chars.next())
                    else {
                        bail!("invalid BUSBITCHARS");
                    };
                    bus = [open, close];
                    tokens.expect(";")?;
                }
                "DESIGN" => {
                    ensure!(fp.design.is_empty(), "multiple DEF designs");
                    fp.design = name(tokens.take()?, bus);
                    tokens.expect(";")?;
                }
                "UNITS" => {
                    tokens.expect("DISTANCE")?;
                    tokens.expect("MICRONS")?;
                    fp.units = coord(tokens.take()?)?;
                    tokens.expect(";")?;
                }
                "DIEAREA" => {
                    fp.die = rect(&tokens.statement()?)
                        .context("only rectangular DIEAREA is supported")?
                }
                "ROW" => fp.rows.push(Row::parse(&mut tokens)?),
                "PINS" | "COMPONENTS" | "BLOCKAGES" | "REGIONS" | "GROUPS" => {
                    fp.parse_section(&mut tokens, keyword, bus)?;
                }
                "FLOORPLANCONSTRAINTS" | "PARTITIONS" => {
                    bail!("unsupported DEF placement constraints in {keyword}")
                }
                "VIAS"
                | "NONDEFAULTRULES"
                | "STYLES"
                | "NETS"
                | "SPECIALNETS"
                | "FILLS"
                | "PROPERTYDEFINITIONS"
                | "SCANCHAINS"
                | "PINPROPERTIES"
                | "SLOTS"
                | "IOTIMINGS"
                | "CONSTRAINTS"
                | "ASSERTIONS"
                | "TIMINGDISABLES" => tokens.skip_section(keyword)?,
                "VERSION" | "NAMESCASESENSITIVE" | "DIVIDERCHAR" | "TECHNOLOGY" | "ARRAY"
                | "FLOORPLAN" | "HISTORY" | "PROPERTY" | "TRACKS" | "GCELLGRID" | "DEFAULTCAP"
                | "COMPONENTMASKSHIFT" => tokens.skip_statement()?,
                other => bail!("unsupported DEF statement {other}"),
            }
        }
        tokens.expect("DESIGN")?;
        ensure!(
            !fp.design.is_empty() && fp.units > 0 && fp.die != [0; 4],
            "floorplan needs DESIGN, UNITS and DIEAREA"
        );
        ensure!(!fp.rows.is_empty(), "floorplan has no placement ROWs");
        Ok(fp)
    }

    /// Read exactly the declared entries. Empty REGIONS and GROUPS sections
    /// are harmless, but a constraint in either section must be rejected.
    fn parse_section(&mut self, tokens: &mut Tokens, section: &str, bus: [char; 2]) -> Result<()> {
        let count = tokens.take()?.parse::<usize>()?;
        tokens.expect(";")?;
        for _ in 0..count {
            tokens.expect("-")?;
            let entry = tokens.statement()?;
            match section {
                "PINS" => self.parse_pin(&entry, bus)?,
                "COMPONENTS" => self.parse_component(&entry, bus)?,
                "BLOCKAGES" => self.parse_blockage(&entry)?,
                _ => bail!("unsupported DEF placement constraints in {section}"),
            }
        }
        tokens.expect("END")?;
        tokens.expect(section)
    }

    /// Each signal pin must have a single unambiguous placement anchor.
    fn parse_pin(&mut self, entry: &[&str], bus: [char; 2]) -> Result<()> {
        let id = name(entry.first().context("missing DEF pin name")?, bus);
        let mut at = None;
        for attribute in entry.split(|&v| v == "+").skip(1) {
            match attribute {
                ["USE", "POWER" | "GROUND", ..] => return Ok(()),
                ["FIXED" | "PLACED" | "COVER", values @ ..] => {
                    let pt = anchor(values)?.0;
                    ensure!(
                        at.replace(pt).is_none_or(|p| p == pt),
                        "ambiguous DEF pin location for {id}"
                    );
                }
                _ => {
                    // Other attributes describe connectivity or pin shapes.
                }
            }
        }
        let p = at.with_context(|| format!("missing assigned location for pin {id}"))?;
        ensure!(
            self.ports.insert(id.clone(), p).is_none(),
            "duplicate DEF pin {id}"
        );
        Ok(())
    }

    /// Keep fixed footprints and rectangular halos as placement exclusions.
    fn parse_component(&mut self, entry: &[&str], bus: [char; 2]) -> Result<()> {
        let [instance, master, attrs @ ..] = entry else {
            bail!("invalid COMPONENTS entry")
        };
        let id = name(instance, bus);
        let mut halo = [0; 4];
        let mut fixed = None;
        for attribute in attrs.split(|&v| v == "+").skip(1) {
            match attribute {
                ["FIXED" | "COVER", values @ ..] => fixed = Some(anchor(values)?),
                ["HALO", l, b, r, t] => {
                    halo = [coord(l)?, coord(b)?, coord(r)?, coord(t)?];
                    ensure!(halo.iter().all(|&n| n >= 0), "invalid HALO for {id}");
                }
                ["REGION" | "HALO", ..] => bail!("unsupported placement constraint on {id}"),
                _ => {
                    // Movable locations and unrelated metadata do not fix a
                    // footprint.
                }
            }
        }
        if let Some((at, orient)) = fixed {
            let item = Fixed {
                master: name(master, bus),
                at,
                orient: orient.to_owned(),
                halo,
            };
            ensure!(
                self.fixed.insert(id.clone(), item).is_none(),
                "duplicate fixed component {id}"
            );
        } else {
            ensure!(
                halo == [0; 4],
                "only fixed components can have a HALO ({id})"
            );
        }
        Ok(())
    }

    /// Ignore routing layers and accept only hard placement rectangles.
    fn parse_blockage(&mut self, entry: &[&str]) -> Result<()> {
        let shapes = match entry {
            ["LAYER", ..] => return Ok(()),
            ["PLACEMENT", shapes @ ..] => shapes,
            _ => bail!("expected PLACEMENT or LAYER blockage"),
        };
        ensure!(!shapes.is_empty(), "empty placement blockage");
        // RECT ( x y ) ( x y ) occupies nine tokens.
        for shape in shapes.chunks(9) {
            ensure!(
                shape.len() == 9 && shape[0] == "RECT",
                "only hard rectangular placement blockages are supported"
            );
            self.blocked.push(rect(&shape[1..])?);
        }
        Ok(())
    }
}
