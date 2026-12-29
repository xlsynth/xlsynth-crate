// SPDX-License-Identifier: Apache-2.0

//! Read placement geometry from LEF. Use the DEF database unit for integer
//! footprints, retaining fractional pin coordinates until wire estimation.

use super::Point;
use super::tokens::Tokens;
use anyhow::{Context, Result, bail, ensure};
use std::collections::{BTreeMap, BTreeSet};

/// LEF symmetry about the X and Y axes. Only horizontal rows are supported.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Symmetry {
    pub x: bool,
    pub y: bool,
}

impl Symmetry {
    /// Axis keywords are case insensitive. Library identifiers keep their
    /// spelling.
    fn parse(axes: &[&str]) -> Self {
        let has_axis = |axis| axes.iter().any(|word| word.eq_ignore_ascii_case(axis));
        Self {
            x: has_axis("X"),
            y: has_axis("Y"),
        }
    }
}

/// Placement site size in DEF database units.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Site {
    pub size: [i64; 2],
    pub symmetry: Symmetry,
}

/// Lateral minimum run and boundary clearance in DBU for an implant layer.
/// These are conservative placement guards, not a process rule interpreter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Implant {
    pub run: i64,
    pub clearance: i64,
}

/// Physical description independent of the order of Liberty cells and pins.
#[derive(Default, Debug, PartialEq)]
pub(super) struct Master {
    pub site: Option<String>,
    pub size: [i64; 2],
    pub symmetry: Symmetry,
    pub pins: BTreeMap<String, Point>,
    pub implants: BTreeSet<String>,
    pub spacer: bool,
}

/// Combined technology and cell library, with no implicit site or layer names.
#[derive(Debug, Default)]
pub(super) struct Geometry {
    pub sites: BTreeMap<String, Site>,
    pub masters: BTreeMap<String, Master>,
    pub implants: BTreeMap<String, Implant>,
    pub grid: Option<f64>,
    pub units: Option<i64>,
}

/// Reject ambiguous definitions, but permit identical repeated entries when
/// reading a bundle of cell LEFs.
fn insert<T: PartialEq>(map: &mut BTreeMap<String, T>, name: &str, value: T) -> Result<()> {
    if let Some(previous) = map.get(name) {
        ensure!(previous == &value, "conflicting LEF definitions for {name}");
    } else {
        map.insert(name.to_owned(), value);
    }
    Ok(())
}

/// Convert physical dimensions on a placement grid without silently snapping.
fn dbu(microns: &str, units: i64) -> Result<i64> {
    let v = real(microns)? * units as f64;
    ensure!(
        v.abs() <= i32::MAX as f64 && (v - v.round()).abs() < 1e-6,
        "dimension {microns} µm is not representable at {units} DBU/µm"
    );
    Ok(v.round() as i64)
}

/// Reject non-finite values before scaling to DEF database units.
fn real(text: &str) -> Result<f64> {
    let n = text
        .parse::<f64>()
        .with_context(|| format!("invalid number {text}"))?;
    ensure!(n.is_finite(), "non-finite coordinate {text}");
    Ok(n)
}

/// Parse a positive, integral footprint shared by sites and macros.
fn parse_size(tokens: &mut Tokens, units: i64) -> Result<[i64; 2]> {
    let width = dbu(tokens.take()?, units)?;
    tokens.expect("BY")?;
    let height = dbu(tokens.take()?, units)?;
    tokens.expect(";")?;
    ensure!(width > 0 && height > 0, "invalid LEF SIZE");
    Ok([width, height])
}

impl Geometry {
    /// Technology must precede cell LEFs so that OBS layers can be classified.
    pub fn parse(&mut self, text: &str, def_units: i64) -> Result<()> {
        let mut tokens = Tokens::new(text);
        while let Some(keyword) = tokens.next()? {
            match keyword {
                "END" => {
                    tokens.expect("LIBRARY")?;
                    break;
                }
                "UNITS" => self.parse_units(&mut tokens, def_units)?,
                "MANUFACTURINGGRID" => {
                    let step = real(tokens.take()?)? * def_units as f64;
                    ensure!(
                        step > 0. && self.grid.replace(step).is_none_or(|old| old == step),
                        "invalid or conflicting manufacturing grid"
                    );
                    tokens.expect(";")?;
                }
                "SITE" => {
                    let id = tokens.take()?;
                    let site = Site::parse(&mut tokens, id, def_units)?;
                    insert(&mut self.sites, id, site)?;
                }
                "LAYER" => {
                    let id = tokens.take()?;
                    if let Some(layer) = parse_implant(&mut tokens, id, def_units)? {
                        insert(&mut self.implants, id, layer)?;
                    }
                }
                "MACRO" => {
                    let id = tokens.take()?;
                    let master = self
                        .parse_master(&mut tokens, id, def_units)
                        .with_context(|| format!("LEF MACRO {id}"))?;
                    insert(&mut self.masters, id, master)?;
                }
                "PROPERTYDEFINITIONS" | "SPACING" | "IRDROP" | "NOISETABLE" | "CORRECTIONTABLE" => {
                    tokens.skip_section(keyword)?
                }
                "VIA" | "VIARULE" | "NONDEFAULTRULE" | "ARRAY" => {
                    let id = tokens.take()?;
                    tokens.skip_section(id)?;
                }
                "BEGINEXT" => while tokens.take()? != "ENDEXT" {},
                _ => tokens.skip_statement()?,
            }
        }
        Ok(())
    }

    /// All LEFs must agree on a database unit that can represent the DEF grid.
    fn parse_units(&mut self, tokens: &mut Tokens, def_units: i64) -> Result<()> {
        while !tokens.eat("END")? {
            if tokens.eat("DATABASE")? {
                tokens.expect("MICRONS")?;
                let lef_units = tokens.take()?.parse::<i64>()?;
                ensure!(
                    lef_units > 0 && lef_units % def_units == 0,
                    "incompatible LEF ({lef_units}) and DEF ({def_units}) database units"
                );
                ensure!(
                    self.units
                        .replace(lef_units)
                        .is_none_or(|other| other == lef_units),
                    "conflicting LEF database units"
                );
            }
            tokens.skip_statement()?;
        }
        tokens.expect("UNITS")
    }

    /// Gather a macro's footprint, pins, and placement-relevant obstructions.
    fn parse_master(&self, tokens: &mut Tokens, id: &str, units: i64) -> Result<Master> {
        let mut master = Master::default();
        let mut origin = [0.; 2];
        while !tokens.eat("END")? {
            match tokens.take()? {
                "CLASS" => master.spacer = tokens.statement()?.contains(&"SPACER"),
                "SIZE" => master.size = parse_size(tokens, units)?,
                "SYMMETRY" => master.symmetry = Symmetry::parse(&tokens.statement()?),
                "ORIGIN" => {
                    origin = [real(tokens.take()?)?, real(tokens.take()?)?];
                    tokens.expect(";")?;
                }
                "SITE" => {
                    let site = tokens.take()?;
                    ensure!(
                        master.site.replace(site.to_owned()).is_none(),
                        "multiple SITE patterns are unsupported"
                    );
                    tokens.expect(";")?;
                }
                "PIN" => {
                    let name = tokens.take()?;
                    if let Some(point) = parse_pin(tokens, name)? {
                        ensure!(
                            master.pins.insert(name.to_owned(), point).is_none(),
                            "duplicate pin {id}.{name}"
                        );
                    }
                }
                "OBS" => self.parse_obstructions(tokens, &mut master)?,
                "DENSITY" => {
                    while !tokens.eat("END")? {
                        tokens.skip_statement()?;
                    }
                }
                "TIMING" => tokens.skip_section("TIMING")?,
                _ => tokens.skip_statement()?,
            }
        }
        tokens.expect(id)?;
        // Translate pin geometry into the placement box after reading ORIGIN.
        for point in master.pins.values_mut() {
            for axis in 0..2 {
                point[axis] = (point[axis] + origin[axis]) * units as f64;
                ensure!(
                    point[axis].abs() <= i32::MAX as f64,
                    "invalid pin coordinate on {id}"
                );
            }
        }
        Ok(master)
    }

    /// Only implant layer membership affects placement at a cell boundary.
    fn parse_obstructions(&self, tokens: &mut Tokens, master: &mut Master) -> Result<()> {
        while !tokens.eat("END")? {
            if tokens.eat("LAYER")? {
                let layer = tokens.take()?;
                if self.implants.contains_key(layer) {
                    master.implants.insert(layer.to_owned());
                }
            }
            tokens.skip_statement()?;
        }
        Ok(())
    }
}

impl Site {
    /// Read the dimensions and supported symmetries of one placement site.
    fn parse(tokens: &mut Tokens, id: &str, units: i64) -> Result<Self> {
        let mut size = None;
        let mut symmetry = Symmetry::default();
        while !tokens.eat("END")? {
            match tokens.take()? {
                "SIZE" => size = Some(parse_size(tokens, units)?),
                "SYMMETRY" => symmetry = Symmetry::parse(&tokens.statement()?),
                "ROWPATTERN" => bail!("unsupported ROWPATTERN on LEF site {id}"),
                _ => tokens.skip_statement()?,
            }
        }
        tokens.expect(id)?;
        let size = size.with_context(|| format!("missing SIZE for site {id}"))?;
        Ok(Self { size, symmetry })
    }
}

/// Use the tightest simple width and spacing for implant runs. A zero
/// parallel run length width also guards transitions in adjacent rows.
fn parse_implant(tokens: &mut Tokens, id: &str, units: i64) -> Result<Option<Implant>> {
    let mut is_implant = false;
    let mut guard = Implant::default();
    let scale = |value: &str| -> Result<i64> {
        let distance = real(value)? * units as f64;
        ensure!(
            distance >= 0. && distance <= i32::MAX as f64,
            "invalid implant rule for {id}"
        );
        Ok((distance - 1e-8).ceil() as i64)
    };
    while !tokens.eat("END")? {
        match tokens.take()? {
            "TYPE" => {
                is_implant = tokens.take()? == "IMPLANT";
                tokens.expect(";")?;
                if !is_implant {
                    tokens.skip_section(id)?;
                    return Ok(None);
                }
            }
            "WIDTH" | "SPACING" if is_implant => {
                guard.run = guard.run.max(scale(tokens.take()?)?);
                tokens.skip_statement()?;
            }
            "PROPERTY" if is_implant => {
                if let ["LEF58_WIDTH", rule] = tokens.statement()?.as_slice() {
                    for width in rule.trim_matches('"').split(';').filter_map(zero_prl_width) {
                        guard.clearance = guard.clearance.max(scale(width)?);
                    }
                }
            }
            _ => tokens.skip_statement()?,
        }
    }
    tokens.expect(id)?;
    Ok(is_implant.then_some(guard))
}

/// Extract a WIDTH value only when its clause specifies ZEROPRL.
fn zero_prl_width(clause: &str) -> Option<&str> {
    let mut words = clause.split_whitespace();
    if words.next()? != "WIDTH" {
        return None;
    }
    let width = words.next()?;
    words.any(|word| word == "ZEROPRL").then_some(width)
}

/// Collect simple rectangles across all PORT blocks of one pin.
fn parse_pin(tokens: &mut Tokens, name: &str) -> Result<Option<Point>> {
    let mut rects = Vec::new();
    while !tokens.eat("END")? {
        if !tokens.eat("PORT")? {
            tokens.skip_statement()?;
            continue;
        }
        while !tokens.eat("END")? {
            if !tokens.eat("RECT")? {
                tokens.skip_statement()?;
                continue;
            }
            let args = tokens.statement()?;
            if let [x, y, u, v] | ["MASK", _, x, y, u, v] = args.as_slice() {
                let rect = [real(x)?, real(y)?, real(u)?, real(v)?];
                ensure!(
                    rect[0] <= rect[2] && rect[1] <= rect[3],
                    "invalid LEF rectangle on pin {name}"
                );
                rects.push(rect);
            }
        }
    }
    tokens.expect(name)?;
    Ok(pin_point(&rects))
}

/// Project the center of the overall bounds onto the nearest rectangle.
/// For disjoint boxes the center alone can lie outside every pin shape.
fn pin_point(rects: &[[f64; 4]]) -> Option<Point> {
    let (first, rest) = rects.split_first()?;
    let mut bounds = *first;
    for rect in rest {
        for axis in 0..2 {
            bounds[axis] = bounds[axis].min(rect[axis]);
            bounds[axis + 2] = bounds[axis + 2].max(rect[axis + 2]);
        }
    }
    let mid = [(bounds[0] + bounds[2]) * 0.5, (bounds[1] + bounds[3]) * 0.5];
    let dist = |p: &Point| (p[0] - mid[0]).abs() + (p[1] - mid[1]).abs();
    rects
        .iter()
        .map(|r| [mid[0].clamp(r[0], r[2]), mid[1].clamp(r[1], r[3])])
        .min_by(|a, b| dist(a).total_cmp(&dist(b)))
}
