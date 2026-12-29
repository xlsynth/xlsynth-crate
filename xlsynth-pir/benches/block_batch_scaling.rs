// SPDX-License-Identifier: Apache-2.0

use criterion::{BatchSize, BenchmarkId, Criterion, black_box, criterion_group, criterion_main};
use xlsynth_pir::BlockBuilder;
use xlsynth_pir::block_cycles::{
    legalize_block_wiring, verify_block_combinational_cycles, verify_block_wiring_cycles,
};
use xlsynth_pir::ir::{FileTable, Package, Type};
use xlsynth_pir::ir_builder::FunctionBatch;

/// Measures insertion of distinct definitions independently of builder setup.
fn bench_distinct_blocks(c: &mut Criterion) {
    let mut group = c.benchmark_group("append_distinct_blocks");
    for count in [128, 256, 512, 1024] {
        group.bench_with_input(BenchmarkId::from_parameter(count), &count, |b, &count| {
            b.iter_batched(
                || (0..count).map(distinct_block).collect::<Vec<_>>(),
                |builders| {
                    let mut package = empty_package();
                    let mut batch = FunctionBatch::new(&mut package).unwrap();
                    for builder in builders {
                        batch.append_block(builder).unwrap();
                    }
                    black_box(package)
                },
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

/// Exercises dependency summaries retained across unrelated child-parent pairs.
fn bench_disjoint_hierarchy(c: &mut Criterion) {
    let mut group = c.benchmark_group("append_disjoint_hierarchy");
    for (pairs, ports) in [(8, 128), (32, 256)] {
        group.bench_with_input(
            BenchmarkId::new("pairs_and_ports", format!("{pairs}x{ports}")),
            &(pairs, ports),
            |b, &(pairs, ports)| {
                b.iter(|| {
                    let mut package = empty_package();
                    let mut batch = FunctionBatch::new(&mut package).unwrap();
                    for pair in 0..pairs {
                        let name = format!("leaf_{pair}");
                        batch.append_block(dense_leaf(&name, ports)).unwrap();
                        let mut parent = BlockBuilder::new(&format!("parent_{pair}"));
                        let input = parent.input_port("x", Type::Bits(1)).unwrap();
                        let instance = parent
                            .instantiate("child", batch.package().get_block(&name).unwrap())
                            .unwrap();
                        for port in 0..ports {
                            parent
                                .instantiation_input(instance, &format!("input_{port}"), input)
                                .unwrap();
                            parent
                                .instantiation_output(instance, &format!("output_{port}"))
                                .unwrap();
                        }
                        batch.append_block(parent).unwrap();
                    }
                    black_box(package)
                });
            },
        );
    }
    group.finish();
}

/// Compare the acyclic fast path with range refinement at fixed graph size.
/// Time construction separately from checking an already built hierarchy.
fn bench_bus_feedback(c: &mut Criterion) {
    let mut group = c.benchmark_group("block_bus_feedback");
    for width in [8, 4096, 65536] {
        let mut child = BlockBuilder::new("relay");
        let input = child.input_port("d", Type::Bits(width)).unwrap();
        child.output_port("q", input).unwrap();
        let base = child.build_package("routing").unwrap();
        for feedback in [false, true] {
            let name = if feedback { "refine" } else { "acyclic" };
            let setup = || (base.clone(), bus_parent(&base, width, feedback));

            // Both cases time one insertion into the same starting package,
            // including initial verification and, for a batch, indexing.
            group.bench_function(BenchmarkId::new(format!("build_{name}"), width), |b| {
                b.iter_batched(
                    setup,
                    |(mut package, top)| {
                        top.build_into_package(&mut package).unwrap();
                        black_box(package)
                    },
                    BatchSize::SmallInput,
                );
            });
            group.bench_function(BenchmarkId::new(format!("batch_{name}"), width), |b| {
                b.iter_batched(
                    setup,
                    |(mut package, top)| {
                        let mut batch = FunctionBatch::new(&mut package).unwrap();
                        batch.append_block(top).unwrap();
                        black_box(package)
                    },
                    BatchSize::SmallInput,
                );
            });

            let (mut package, top) = setup();
            top.build_into_package(&mut package).unwrap();
            let root = package.get_block("parent").unwrap();
            group.bench_function(BenchmarkId::new(name, width), |b| {
                b.iter(|| verify_block_wiring_cycles(black_box(root), black_box(&package)).unwrap())
            });
            if feedback {
                group.bench_function(BenchmarkId::new("legalize", width), |b| {
                    b.iter(|| legalize_block_wiring(black_box(&package), "parent").unwrap())
                });
            } else {
                // Compare both policies on exactly the same acyclic input.
                group.bench_function(BenchmarkId::new("whole_vector", width), |b| {
                    b.iter(|| {
                        verify_block_combinational_cycles(black_box(root), black_box(&package))
                            .unwrap()
                    })
                });
            }
        }
    }
    group.finish();
}

/// Drive the high half from either the seed or the relayed low half.
fn bus_parent(package: &Package, width: usize, feedback: bool) -> BlockBuilder {
    let mut top = BlockBuilder::new("parent");
    let seed = top.input_port("seed", Type::Bits(width / 2)).unwrap();
    let relay = top
        .instantiate("u", package.get_block("relay").unwrap())
        .unwrap();
    let output = top.instantiation_output(relay, "q").unwrap();
    let low = top.bit_slice(output, 0, width / 2).unwrap();
    let input = top
        .concat(&[if feedback { low } else { seed }, seed])
        .unwrap();
    top.instantiation_input(relay, "d", input).unwrap();
    top.output_port("out", output).unwrap();
    top
}

/// Creates one small combination of slices for the distinct-definition sweep.
fn distinct_block(index: usize) -> BlockBuilder {
    let mut builder = BlockBuilder::new(&format!("lane_{index}"));
    let input = builder.input_port("a", Type::Bits(32)).unwrap();
    let lo = builder.bit_slice(input, 0, 16).unwrap();
    let hi = builder.bit_slice(input, 16, 16).unwrap();
    let swapped = builder.concat(&[lo, hi]).unwrap();
    builder.output_port("y", swapped).unwrap();
    builder
}

/// Creates a child whose every output depends on every input.
fn dense_leaf(name: &str, ports: usize) -> BlockBuilder {
    let mut builder = BlockBuilder::new(name);
    let mut sum = builder.input_port("input_0", Type::Bits(1)).unwrap();
    for port in 1..ports {
        let input = builder
            .input_port(&format!("input_{port}"), Type::Bits(1))
            .unwrap();
        sum = builder.add(sum, input).unwrap();
    }
    for port in 0..ports {
        builder.output_port(&format!("output_{port}"), sum).unwrap();
    }
    builder
}

/// Creates the verified empty destination for each measured batch.
fn empty_package() -> Package {
    Package {
        name: "batch_scaling".into(),
        file_table: FileTable::new(),
        members: Vec::new(),
        top: None,
    }
}

criterion_group!(
    block_batch_scaling,
    bench_distinct_blocks,
    bench_disjoint_hierarchy,
    bench_bus_feedback
);
criterion_main!(block_batch_scaling);
