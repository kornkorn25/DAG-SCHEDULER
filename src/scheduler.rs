use std::thread;
use std::time::{Duration, Instant};

use crate::dag::{ComputeDAG, DagTracker, OpKind};
use crate::deque::{StealResult, WorkStealingDeque};
use crate::stats::RunStats;
use crate::tensor::{self, TensorStore};

/// Execute a single DAG node: read inputs from the store, compute,
/// write the output back to the store.
fn execute_node(node_id: usize, dag: &ComputeDAG, store: &TensorStore) {
    let node = &dag.nodes[node_id];

    let output = match &node.kind {
        OpKind::Input => {
            // Input nodes are pre-populated. Nothing to compute.
            // (The main function writes random tensors for Input nodes
            //  before the scheduler starts.)
            return;
        }
        OpKind::MatMul => {
            let a = store.read(node.deps[0]);
            let b = store.read(node.deps[1]);
            tensor::matmul(&a, &b)
        }
        OpKind::ElemAdd => {
            let a = store.read(node.deps[0]);
            let b = store.read(node.deps[1]);
            tensor::elem_add(&a, &b)
        }
        OpKind::ReLU => {
            let a = store.read(node.deps[0]);
            tensor::relu(&a)
        }
        OpKind::Softmax => {
            let a = store.read(node.deps[0]);
            tensor::softmax(&a)
        }
        OpKind::Transpose => {
            let a = store.read(node.deps[0]);
            tensor::transpose(&a)
        }
        OpKind::Concat { axis } => {
            let a = store.read(node.deps[0]);
            let b = store.read(node.deps[1]);
            tensor::concat(&a, &b, *axis)
        }
        OpKind::LayerNorm => {
            let a = store.read(node.deps[0]);
            tensor::layer_norm(&a)
        }
    };

    store.write(node_id, output);
}

/// Execute the DAG sequentially (single-threaded, topological order).
///
/// This serves as the **reference implementation** for correctness
/// validation. Students should ensure their parallel scheduler
/// produces the same final outputs.
pub fn execute_sequential(dag: &ComputeDAG, store: &TensorStore) -> Duration {
    let tracker = DagTracker::new(dag);
    let start = Instant::now();

    // Simple BFS-like topological execution.
    let mut ready: Vec<usize> = tracker.get_ready_nodes();

    while !ready.is_empty() {
        let mut next_ready = Vec::new();
        for node_id in ready {
            execute_node(node_id, dag, store);
            let newly_ready = tracker.mark_complete(node_id);
            next_ready.extend(newly_ready);
        }
        ready = next_ready;
    }

    assert!(tracker.all_complete(), "Sequential execution did not complete all nodes");
    start.elapsed()
}

/// The work-stealing DAG scheduler.
pub struct Scheduler {
    num_workers: usize,
}

impl Scheduler {
    pub fn new(num_workers: usize) -> Self {
        assert!(num_workers > 0);
        Self { num_workers }
    }

    /// Execute the DAG using work-stealing parallelism.
    ///
    /// Returns execution statistics.
    pub fn run(&self, dag: &ComputeDAG, store: &TensorStore) -> RunStats {
        let num_workers = self.num_workers;
        let tracker = DagTracker::new(dag);

        const MIN_BACKOFF: Duration = Duration::from_micros(1);
        const MAX_BACKOFF: Duration = Duration::from_micros(100);

        // 1. One deque per worker.
        let deques: Vec<WorkStealingDeque<usize>> =
            (0..num_workers).map(|_| WorkStealingDeque::new()).collect();

        // 2. Seed initial ready nodes round-robin.
        let ready = tracker.get_ready_nodes();
        for (i, node_id) in ready.into_iter().enumerate() {
            deques[i % num_workers].push(node_id);
        }

        let start = Instant::now();

        // 3. Spawn workers (scoped — they can borrow dag, store, deques, tracker).
        let per_worker: Vec<(usize, usize, Duration)> = thread::scope(|s| {
            let deques_ref = &deques;
            let tracker_ref = &tracker;

            let handles: Vec<_> = (0..num_workers)
                .map(|worker_id| {
                    s.spawn(move || {
                        let my_deque = &deques_ref[worker_id];
                        let mut tasks_done: usize = 0;
                        let mut steals: usize = 0;
                        let mut idle_time = Duration::ZERO;
                        let mut backoff = MIN_BACKOFF;
                        // Per-worker xorshift state, seeded from worker_id.
                        let mut rng_state: u64 = (worker_id as u64)
                            .wrapping_mul(0x9E3779B97F4A7C15)
                            .wrapping_add(1);

                        loop {
                            // Fast path: try local pop (LIFO).
                            let mut task = my_deque.pop();

                            // Slow path: steal from a random victim.
                            if task.is_none() && num_workers > 1 {
                                for _ in 0..num_workers {
                                    rng_state ^= rng_state << 13;
                                    rng_state ^= rng_state >> 7;
                                    rng_state ^= rng_state << 17;
                                    let v_idx =
                                        (rng_state as usize) % (num_workers - 1);
                                    // Map [0..num_workers-1) to [0..num_workers) skipping self.
                                    let victim = if v_idx >= worker_id {
                                        v_idx + 1
                                    } else {
                                        v_idx
                                    };
                                    match deques_ref[victim].steal() {
                                        StealResult::Success(t) => {
                                            steals += 1;
                                            task = Some(t);
                                            break;
                                        }
                                        StealResult::Conflict => continue,
                                        StealResult::Empty => continue,
                                    }
                                }
                            }

                            match task {
                                Some(node_id) => {
                                    // 1. Execute the node.
                                    execute_node(node_id, dag, store);
                                    // 2. Increment task counter.
                                    tasks_done += 1;
                                    // 3 & 4. Mark complete and push newly-ready successors.
                                    for n in tracker_ref.mark_complete(node_id) {
                                        my_deque.push(n);
                                    }
                                    // 5. Reset backoff.
                                    backoff = MIN_BACKOFF;
                                }
                                None => {
                                    // 6. Nothing to do — exit if DAG is finished.
                                    if tracker_ref.all_complete() {
                                        break;
                                    }
                                    // 7. Exponential backoff while waiting for work.
                                    thread::sleep(backoff);
                                    idle_time += backoff;
                                    backoff = (backoff * 2).min(MAX_BACKOFF);
                                }
                            }
                        }

                        (tasks_done, steals, idle_time)
                    })
                })
                .collect();

            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect()
        });

        let total_time = start.elapsed();

        // 5. Build stats from per-worker results.
        let mut stats = RunStats::new(dag.name.clone(), num_workers);
        stats.total_time = total_time;
        stats.total_tasks = dag.nodes.len();
        stats.tasks_per_worker = per_worker.iter().map(|s| s.0).collect();
        stats.steals_per_worker = per_worker.iter().map(|s| s.1).collect();
        stats.idle_time_per_worker = per_worker.iter().map(|s| s.2).collect();
        stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dag::{build_diamond_dag, build_wide_fan_dag, build_transformer_layer_dag};
    use crate::tensor::Tensor;

    /// Helper: initialize Input nodes with random tensors.
    fn init_inputs(dag: &ComputeDAG, store: &TensorStore) {
        for node in &dag.nodes {
            if matches!(node.kind, OpKind::Input) {
                let (rows, cols) = node.output_shape;
                store.write(node.id, Tensor::random(rows, cols));
            }
        }
    }

    /// Helper: get the ID of the last node in the DAG (the final output).
    fn last_node(dag: &ComputeDAG) -> usize {
        dag.nodes.len() - 1
    }

    /// Verify that parallel execution matches sequential execution.
    fn verify_correctness(dag: &ComputeDAG, num_workers: usize) {
        // Sequential run.
        let store_seq = TensorStore::new(dag.nodes.len());
        init_inputs(dag, &store_seq);
        execute_sequential(dag, &store_seq);
        let expected = store_seq.read(last_node(dag));

        // Parallel run (re-use same inputs).
        let store_par = TensorStore::new(dag.nodes.len());
        // Copy inputs from sequential store.
        for node in &dag.nodes {
            if matches!(node.kind, OpKind::Input) {
                store_par.write(node.id, store_seq.read(node.id));
            }
        }

        let scheduler = Scheduler::new(num_workers);
        scheduler.run(dag, &store_par);
        let actual = store_par.read(last_node(dag));

        // Compare outputs (allowing small floating-point differences).
        assert_eq!(expected.rows, actual.rows);
        assert_eq!(expected.cols, actual.cols);
        for i in 0..expected.data.len() {
            let diff = (expected.data[i] - actual.data[i]).abs();
            assert!(
                diff < 1e-4,
                "Output mismatch at index {}: expected {}, got {} (diff={})",
                i, expected.data[i], actual.data[i], diff
            );
        }
    }

    #[test]
    fn test_diamond_correctness() {
        let dag = build_diamond_dag(16, 16);
        verify_correctness(&dag, 2);
        verify_correctness(&dag, 4);
    }

    #[test]
    fn test_wide_fan_correctness() {
        let dag = build_wide_fan_dag(8, 16, 16);
        verify_correctness(&dag, 2);
        verify_correctness(&dag, 4);
    }

    #[test]
    fn test_transformer_correctness() {
        let dag = build_transformer_layer_dag(8, 16);
        verify_correctness(&dag, 2);
        verify_correctness(&dag, 4);
    }
}
