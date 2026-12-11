// SPDX-License-Identifier: Apache-2.0
module top(lo, hi, y);
  input [1:0] lo;
  input [1:0] hi;
  output [3:0] y;
  assign y[1:0] = lo;
  assign y[3:2] = hi;
endmodule
