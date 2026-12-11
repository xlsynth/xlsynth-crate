// SPDX-License-Identifier: Apache-2.0
module top(data, enable, clk, y);
  input data;
  input enable;
  input clk;
  output y;
  wire hold;
  INV u_hold (.A(enable), .Y(hold));
  DFFEN u_pipe (.DATA(data), .LOAD(enable), .HOLD(hold), .PRIOR(y),
                 .CLK(clk), .Q(y));
endmodule
