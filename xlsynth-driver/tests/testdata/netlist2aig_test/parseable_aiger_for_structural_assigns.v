// SPDX-License-Identifier: Apache-2.0
module top(a, b, y);
  input a;
  input b;
  output y;
  wire n;
  assign n = a & b;
  assign y = ~n;
endmodule
