use std::time::Duration;

/// Statistics collected during a DAG execution run.
#[derive(Debug, Clone)]
pub struct RunStats {
    /// Name of the DAG that was executed.
    pub dag_name: String,
    /// Number of worker threads.
    pub num_workers: usize,
    /// Total wall-clock time for the execution.
    pub total_time: Duration,
    /// Number of tasks each worker executed.
    pub tasks_per_worker: Vec<usize>,
    /// Number of successful steals per worker.
    pub steals_per_worker: Vec<usize>,
    /// Time each worker spent idle (failing to find work).
    pub idle_time_per_worker: Vec<Duration>,
    /// Total number of tasks executed.
    pub total_tasks: usize,
}

impl RunStats {
    /// Create an empty stats struct for N workers.
    pub fn new(dag_name: String, num_workers: usize) -> Self {
        Self {
            dag_name,
            num_workers,
            total_time: Duration::ZERO,
            tasks_per_worker: vec![0; num_workers],
            steals_per_worker: vec![0; num_workers],
            idle_time_per_worker: vec![Duration::ZERO; num_workers],
            total_tasks: 0,
        }
    }

    /// Print a formatted report.
    pub fn report(&self) {
        let total_steals: usize = self.steals_per_worker.iter().sum();
        let steal_pct = if self.total_tasks > 0 {
            total_steals as f64 / self.total_tasks as f64 * 100.0
        } else {
            0.0
        };

        println!();
        println!(
            "===== DAG: {} =====",
            self.dag_name
        );
        println!("Workers:        {}", self.num_workers);
        println!(
            "Total time:     {:.1}ms",
            self.total_time.as_secs_f64() * 1000.0
        );
        println!("Tasks executed: {}", self.total_tasks);
        println!(
            "Steals:         {} ({:.1}%)",
            total_steals, steal_pct
        );
        println!(
            "Worker load:    {:?}",
            self.tasks_per_worker
        );
        println!(
            "Worker idle:    [{}]",
            self.idle_time_per_worker
                .iter()
                .map(|d| format!("{:.1}ms", d.as_secs_f64() * 1000.0))
                .collect::<Vec<_>>()
                .join(", ")
        );
        println!(
            "{}",
            "=".repeat(30 + self.dag_name.len())
        );
    }

    /// Print a comparison table for multiple runs.
    pub fn compare(runs: &[RunStats]) {
        if runs.is_empty() {
            return;
        }

        let baseline = runs[0].total_time.as_secs_f64();

        println!();
        println!(
            "{:<10} {:>12} {:>10} {:>10} {:>12}",
            "Workers", "Time (ms)", "Speedup", "Steals", "Steal Rate"
        );
        println!("{}", "-".repeat(58));

        for run in runs {
            let time_ms = run.total_time.as_secs_f64() * 1000.0;
            let speedup = baseline / run.total_time.as_secs_f64();
            let total_steals: usize = run.steals_per_worker.iter().sum();
            let steal_rate = if run.total_tasks > 0 {
                total_steals as f64 / run.total_tasks as f64 * 100.0
            } else {
                0.0
            };

            println!(
                "{:<10} {:>12.1} {:>9.2}x {:>10} {:>11.1}%",
                run.num_workers, time_ms, speedup, total_steals, steal_rate
            );
        }
        println!();
    }
}
