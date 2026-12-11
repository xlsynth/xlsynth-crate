// SPDX-License-Identifier: Apache-2.0
module top(a, b, y, ignored);
  input [1:0] a;
  input b;
  output [1:0] y;
  output ignored;
  INV u_y0 (.A(a[0]), .Y(y[0]));
  INV u_y1 (.A(a[1]), .Y(y[1]));
  assign ignored = b;
endmodule
