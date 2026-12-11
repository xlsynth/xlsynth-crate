// SPDX-License-Identifier: Apache-2.0
module top(a, y);
  input [0:3] a;
  output [0:3] y;
  assign y[0:2] = a[0:2];
  assign y[3] = a[3];
endmodule
