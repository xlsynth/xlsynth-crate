module \priority ;
  for (genvar i = 0; i < 1; i = i + 1) begin
    for (genvar \wire  = 0; \wire  < 1; \wire  = \wire  + 1) begin : \case
      localparam logic \reg  = \wire ;
      localparam value = \reg ;
    end
  end
endmodule
module top;
  \priority  u_child (

  );
endmodule
