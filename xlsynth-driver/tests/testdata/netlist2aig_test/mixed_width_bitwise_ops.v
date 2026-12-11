// SPDX-License-Identifier: Apache-2.0
module top(a, y);
  input [3:0] a;
  output [3:0] y;
  assign y = a & 1'b1;
endmodule
