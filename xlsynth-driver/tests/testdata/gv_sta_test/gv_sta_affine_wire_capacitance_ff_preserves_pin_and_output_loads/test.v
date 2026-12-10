// SPDX-License-Identifier: Apache-2.0
module m(a,y); input a; output y; wire n; BUF a0(.A(a),.Y(n)); BUF a1(.A(n),.Y(y)); endmodule
