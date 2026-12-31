# Optional differential tests

Run these commands from the workspace root with `iverilog` and `vvp` on
`PATH`. If simulators disagree, consult the IEEE SystemVerilog Language
Reference Manual to determine the expected behavior.

```sh
cargo test -p xlsynth-vastly --features reference-sim-tests
```

## Comparing VCD traces

To compare one combinational design, run both simulators with the same
inputs. The command reports differences in VCD timestamps and signal values.

```sh
cargo run -p xlsynth-vastly --bin vastly-sim-combo -- /path/to/foo.combo.v \
  --inputs "0xf00,0xba5;0x0000,0x3f80" \
  --vcd-out ./combo.vcd \
  --compare-to-reference-sim=iverilog
```
