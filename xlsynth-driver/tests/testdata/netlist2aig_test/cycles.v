// SPDX-License-Identifier: Apache-2.0
module top(a, y);
  input a;
  output y;
  wire n;
  assign n = y;
  assign y = n;
endmodule
