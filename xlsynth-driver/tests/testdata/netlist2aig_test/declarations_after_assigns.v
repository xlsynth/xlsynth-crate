// SPDX-License-Identifier: Apache-2.0
module top(a, y);
  assign y[3:0] = a;
  input [3:0] a;
  output [3:0] y;
endmodule
