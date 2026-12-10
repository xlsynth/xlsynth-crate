// SPDX-License-Identifier: Apache-2.0
module top(a, y);
  input [1:0] a;
  output y;
  wire [1:0] tmp;
  assign tmp = {a[0], a[1]};
  BUF u0 (.A(tmp[1]), .Y(y));
endmodule
