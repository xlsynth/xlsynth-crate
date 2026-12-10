// SPDX-License-Identifier: Apache-2.0
module helper(a, y);
  input a;
  output y;
  assign y = a;
endmodule

module top(a, y);
  input [1:0] a;
  output [1:0] y;
  assign y = a;
endmodule
