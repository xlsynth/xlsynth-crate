// SPDX-License-Identifier: Apache-2.0
module top(enable, data_1, data_10, data_2, result_1, result_2);
  input enable;
  input data_1;
  input data_10;
  input data_2;
  output result_1;
  output result_2;
  XOR2 u_result_1 (.A(data_1), .B(data_10), .Y(result_1));
  AND2 u_result_2 (.A(data_2), .B(enable), .Y(result_2));
endmodule
