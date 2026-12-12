// SPDX-License-Identifier: Apache-2.0
import float64;

type F64 = float64::F64;

// Restore the leading bit, including for subnormal inputs.
fn normalized(x: F64) -> (uN[107], s16) {
  let hidden = x.bexp != u11:0;
  let mantissa = hidden ++ x.fraction;
  let shift = clz(mantissa);
  let exponent = (x.bexp as s16) + (!hidden as s16) - (shift as s16);
  ((mantissa << shift) as uN[107], exponent)
}

// Binary64 division with gradual underflow, nearest-even rounding and canonical NaNs.
pub fn div(x: F64, y: F64) -> F64 {
  let (a, ax) = normalized(x);
  let (b, bx) = normalized(y);
  let sign = x.sign ^ y.sign;
  let renorm = a < b;
  let e = ax - bx + s16:1023 - (renorm as s16);

  // Divide once, retaining a guard bit. Subnormal results have fewer significant bits.
  let shift = if e > s16:0 { u32:53 } else { (e + s16:52) as u32 };
  let numerator = (a << (renorm as u32)) << shift;
  let denominator = b | ((b == uN[107]:0) as uN[107]);
  let q = numerator / denominator;
  let sticky = q * denominator != numerator;
  let up = q[0+:u1] && (sticky || q[1+:u1]);

  // Adding the leading bit to e - 1 also handles carries across exponent boundaries.
  let base = if e > s16:0 { (e - s16:1) as u63 } else { u63:0 };
  let encoded = (base << u32:52) + ((q >> u32:1) as u63) + (up as u63);
  let invalid = (a == uN[107]:0 && b == uN[107]:0) || (float64::is_inf(x) && float64::is_inf(y));
  if float64::is_nan(x) || float64::is_nan(y) || invalid {
    float64::qnan()
  } else if float64::is_inf(x) || b == uN[107]:0 {
    float64::inf(sign)
  } else if float64::is_inf(y) || a == uN[107]:0 || e < s16:-52 {
    float64::zero(sign)
  } else if e >= s16:2047 {
    float64::inf(sign)
  } else {
    float64::unflatten(sign ++ encoded)
  }
}
