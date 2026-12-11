// SPDX-License-Identifier: Apache-2.0
module top(a, y);
  input a;
  output [3:0] y;
  assign y[3:1] = y[2:0];
  assign y[0] = a;
endmodule
