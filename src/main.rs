mod dag;
mod deque;
mod scheduler;
mod stats;
mod tensor;

use dag::{build_diamond_dag, build_transformer_layer_dag, build_wide_fan_dag, OpKind};
use scheduler::{execute_sequential, Scheduler};
use stats::RunStats;
use tensor::{Tensor, TensorStore};

/// Initialize Input nodes in a DAG with random tensors.
fn init_inputs(dag: &dag::ComputeDAG, store: &TensorStore) {
    for node in &dag.nodes {
        if matches!(node.kind, OpKind::Input) {
            let (rows, cols) = node.output_shape;
            store.write(node.id, Tensor::random(rows, cols));
        }
    }
}

/// Copy Input node tensors from one store to another (for fair comparison).
fn copy_inputs(dag: &dag::ComputeDAG, from: &TensorStore, to: &TensorStore) {
    for node in &dag.nodes {
        if matches!(node.kind, OpKind::Input) {
            to.write(node.id, from.read(node.id));
        }
    }
}

/// Run a benchmark suite: sequential + parallel at various worker counts.
fn benchmark_dag(dag: &dag::ComputeDAG, worker_counts: &[usize]) {
    println!("\n {}", "=".repeat(60));
    println!("Benchmarking: {}", dag.name);
    println!("Nodes: {}", dag.nodes.len());
    println!("{}", "=".repeat(60));

    // Create a reference store with random inputs.
    let ref_store = TensorStore::new(dag.nodes.len());
    init_inputs(dag, &ref_store);

    // Sequential baseline.
    let seq_store = TensorStore::new(dag.nodes.len());
    copy_inputs(dag, &ref_store, &seq_store);
    let seq_time = execute_sequential(dag, &seq_store);
    println!("\nSequential: {:.1}ms", seq_time.as_secs_f64() * 1000.0);

    // Parallel runs.
    let mut all_stats = vec![];

    // Add a "1 worker" entry using sequential time for speedup baseline.
    let mut baseline_stats = RunStats::new(dag.name.clone(), 1);
    baseline_stats.total_time = seq_time;
    baseline_stats.total_tasks = dag.nodes.len();
    baseline_stats.tasks_per_worker = vec![dag.nodes.len()];
    baseline_stats.steals_per_worker = vec![0];
    baseline_stats.idle_time_per_worker = vec![std::time::Duration::ZERO];
    all_stats.push(baseline_stats);

    for &num_workers in worker_counts {
        if num_workers <= 1 {
            continue;
        }

        let par_store = TensorStore::new(dag.nodes.len());
        copy_inputs(dag, &ref_store, &par_store);

        let sched = Scheduler::new(num_workers);
        let stats = sched.run(dag, &par_store);
        stats.report();
        all_stats.push(stats);
    }

    // Comparison table.
    println!("\n--- Speedup Summary ---");
    RunStats::compare(&all_stats);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();

    // Parse optional --size flag (default: 64).
    let size: usize = args
        .iter()
        .position(|a| a == "--size")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);

    let worker_counts = vec![1, 2, 4, 8];

    println!("╔══════════════════════════════════════════════════╗");
    println!("║   Work-Stealing DAG Scheduler — Benchmarks      ║");
    println!("║   Tensor size: {}x{}                              ║", size, size);
    println!("╚══════════════════════════════════════════════════╝");

    // --- Diamond DAG ---
    let diamond = build_diamond_dag(size, size);
    benchmark_dag(&diamond, &worker_counts);

    // --- Wide-Fan DAG ---
    let wide_fan = build_wide_fan_dag(8, size, size);
    benchmark_dag(&wide_fan, &worker_counts);

    // --- Transformer Layer DAG ---
    let transformer = build_transformer_layer_dag(size, size);
    benchmark_dag(&transformer, &worker_counts);

    println!("\nAll benchmarks complete.");
}
