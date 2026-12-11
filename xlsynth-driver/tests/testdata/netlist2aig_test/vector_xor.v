// SPDX-License-Identifier: Apache-2.0
module top(a, b, y);
  input [1:0] a;
  input [1:0] b;
  output [1:0] y;
  assign y = a ^ b;
endmodule
