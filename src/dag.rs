use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

// ═══════════════════════════════════════════════════
// DAG Definition Types
// ═══════════════════════════════════════════════════

/// The kind of tensor operation a DAG node performs.
#[derive(Debug, Clone)]
pub enum OpKind {
    /// Leaf node: stores a pre-initialized tensor (no computation).
    Input,
    /// Matrix multiply: C = deps[0] @ deps[1].
    MatMul,
    /// Element-wise addition: C = deps[0] + deps[1].
    ElemAdd,
    /// Element-wise ReLU: C = max(0, deps[0]).
    ReLU,
    /// Row-wise softmax of deps[0].
    Softmax,
    /// Transpose of deps[0] (used for K^T in attention).
    Transpose,
    /// Concatenate deps[0] and deps[1] along the given axis.
    Concat { axis: usize },
    /// Layer normalization of deps[0].
    LayerNorm,
}

/// A single node in the computation DAG.
#[derive(Debug, Clone)]
pub struct OpNode {
    /// Unique node ID (index into ComputeDAG::nodes).
    pub id: usize,
    /// Human-readable name (e.g., "Q0 = X @ Wq0").
    pub name: String,
    /// The operation this node performs.
    pub kind: OpKind,
    /// IDs of nodes whose outputs are inputs to this node.
    pub deps: Vec<usize>,
    /// Shape of this node's output tensor (rows, cols).
    pub output_shape: (usize, usize),
}

/// A complete computation graph.
#[derive(Debug, Clone)]
pub struct ComputeDAG {
    pub nodes: Vec<OpNode>,
    pub name: String,
}

// ═══════════════════════════════════════════════════
// DAG Builders (provided)
// ═══════════════════════════════════════════════════

/// Build a simple diamond DAG:
///
///     [0] A
///    /     \
/// [1] B   [2] C
///    \     /
///     [3] D
///
/// A is Input. B = ReLU(A). C = ReLU(A). D = ElemAdd(B, C).
pub fn build_diamond_dag(rows: usize, cols: usize) -> ComputeDAG {
    ComputeDAG {
        name: format!("Diamond ({}x{})", rows, cols),
        nodes: vec![
            OpNode { id: 0, name: "A (input)".into(), kind: OpKind::Input, deps: vec![], output_shape: (rows, cols) },
            OpNode { id: 1, name: "B = ReLU(A)".into(), kind: OpKind::ReLU, deps: vec![0], output_shape: (rows, cols) },
            OpNode { id: 2, name: "C = ReLU(A)".into(), kind: OpKind::ReLU, deps: vec![0], output_shape: (rows, cols) },
            OpNode { id: 3, name: "D = B + C".into(), kind: OpKind::ElemAdd, deps: vec![1, 2], output_shape: (rows, cols) },
        ],
    }
}

/// Build a wide-fan DAG:
///
///        [0] Root
///       / | | | \
///     [1][2]...[N]  (all ReLU of root)
///       \ | | | /
///      [N+1] Sink   (sum via sequential adds)
///
/// Tests maximum parallelism at the fan-out level.
pub fn build_wide_fan_dag(fan_width: usize, rows: usize, cols: usize) -> ComputeDAG {
    let mut nodes = Vec::new();

    // Node 0: Input root
    nodes.push(OpNode {
        id: 0,
        name: "Root (input)".into(),
        kind: OpKind::Input,
        deps: vec![],
        output_shape: (rows, cols),
    });

    // Nodes 1..=fan_width: independent ReLU operations
    for i in 1..=fan_width {
        nodes.push(OpNode {
            id: i,
            name: format!("Fan_{} = ReLU(Root)", i),
            kind: OpKind::ReLU,
            deps: vec![0],
            output_shape: (rows, cols),
        });
    }

    // Sink: sequentially add all fan outputs.
    // We chain adds: tmp1 = fan[1]+fan[2], tmp2 = tmp1+fan[3], ...
    if fan_width >= 2 {
        let first_tmp_id = fan_width + 1;
        // First add: fan[1] + fan[2]
        nodes.push(OpNode {
            id: first_tmp_id,
            name: "Sink_add_1".into(),
            kind: OpKind::ElemAdd,
            deps: vec![1, 2],
            output_shape: (rows, cols),
        });
        // Chain remaining adds
        for i in 3..=fan_width {
            let node_id = first_tmp_id + i - 2;
            nodes.push(OpNode {
                id: node_id,
                name: format!("Sink_add_{}", i - 1),
                kind: OpKind::ElemAdd,
                deps: vec![node_id - 1, i],
                output_shape: (rows, cols),
            });
        }
    } else {
        // fan_width == 1: sink is just the single fan node
        // (nothing extra needed)
    }

    ComputeDAG {
        name: format!("Wide-Fan (width={}, {}x{})", fan_width, rows, cols),
        nodes,
    }
}

/// Build a 2-head transformer self-attention layer DAG.
///
/// This creates the 31-node graph described in the assignment spec.
/// See Section 4 for the full diagram.
pub fn build_transformer_layer_dag(seq_len: usize, embed_dim: usize) -> ComputeDAG {
    let head_dim = embed_dim / 2; // 2 heads
    let mut nodes = Vec::new();
    let mut id = 0;

    macro_rules! node {
        ($name:expr, $kind:expr, $deps:expr, $shape:expr) => {{
            let nid = id;
            nodes.push(OpNode {
                id: nid,
                name: $name.to_string(),
                kind: $kind,
                deps: $deps,
                output_shape: $shape,
            });
            id += 1;
            nid
        }};
    }

    // Input and weight matrices
    let x   = node!("X (input)",  OpKind::Input, vec![], (seq_len, embed_dim));    // 0
    let wq0 = node!("Wq0",        OpKind::Input, vec![], (embed_dim, head_dim));    // 1
    let wk0 = node!("Wk0",        OpKind::Input, vec![], (embed_dim, head_dim));    // 2
    let wv0 = node!("Wv0",        OpKind::Input, vec![], (embed_dim, head_dim));    // 3
    let wq1 = node!("Wq1",        OpKind::Input, vec![], (embed_dim, head_dim));    // 4
    let wk1 = node!("Wk1",        OpKind::Input, vec![], (embed_dim, head_dim));    // 5
    let wv1 = node!("Wv1",        OpKind::Input, vec![], (embed_dim, head_dim));    // 6

    // QKV projections (6 independent matmuls)
    let q0 = node!("Q0 = X @ Wq0", OpKind::MatMul, vec![x, wq0], (seq_len, head_dim));  // 7
    let k0 = node!("K0 = X @ Wk0", OpKind::MatMul, vec![x, wk0], (seq_len, head_dim));  // 8
    let v0 = node!("V0 = X @ Wv0", OpKind::MatMul, vec![x, wv0], (seq_len, head_dim));  // 9
    let q1 = node!("Q1 = X @ Wq1", OpKind::MatMul, vec![x, wq1], (seq_len, head_dim));  // 10
    let k1 = node!("K1 = X @ Wk1", OpKind::MatMul, vec![x, wk1], (seq_len, head_dim));  // 11
    let v1 = node!("V1 = X @ Wv1", OpKind::MatMul, vec![x, wv1], (seq_len, head_dim));  // 12

    // Attention scores (Q @ K^T) — we inline the transpose into the matmul
    // by transposing K first, then multiplying.
    let k0t = node!("K0T = K0.T",  OpKind::Transpose, vec![k0], (head_dim, seq_len));   // 13
    let s0  = node!("S0 = Q0 @ K0T", OpKind::MatMul, vec![q0, k0t], (seq_len, seq_len)); // 14

    let k1t = node!("K1T = K1.T",  OpKind::Transpose, vec![k1], (head_dim, seq_len));   // 15
    let s1  = node!("S1 = Q1 @ K1T", OpKind::MatMul, vec![q1, k1t], (seq_len, seq_len)); // 16

    // Softmax
    let a0 = node!("A0 = softmax(S0)", OpKind::Softmax, vec![s0], (seq_len, seq_len));  // 17
    let a1 = node!("A1 = softmax(S1)", OpKind::Softmax, vec![s1], (seq_len, seq_len));  // 18

    // Attention output (A @ V)
    let o0 = node!("O0 = A0 @ V0", OpKind::MatMul, vec![a0, v0], (seq_len, head_dim));  // 19
    let o1 = node!("O1 = A1 @ V1", OpKind::MatMul, vec![a1, v1], (seq_len, head_dim));  // 20

    // Concat heads
    let cat = node!("Concat(O0, O1)", OpKind::Concat { axis: 1 }, vec![o0, o1], (seq_len, embed_dim)); // 21

    // Output projection
    let wo   = node!("Wo", OpKind::Input, vec![], (embed_dim, embed_dim));               // 22
    let proj = node!("Proj = Concat @ Wo", OpKind::MatMul, vec![cat, wo], (seq_len, embed_dim)); // 23

    // Residual add + LayerNorm
    let res1 = node!("ResAdd = X + Proj", OpKind::ElemAdd, vec![x, proj], (seq_len, embed_dim)); // 24
    let ln1  = node!("LN1 = LayerNorm(ResAdd)", OpKind::LayerNorm, vec![res1], (seq_len, embed_dim)); // 25

    // Feed-forward network
    let w1  = node!("W1 (FF)", OpKind::Input, vec![], (embed_dim, embed_dim * 4));       // 26
    let ff1 = node!("FF1 = LN1 @ W1", OpKind::MatMul, vec![ln1, w1], (seq_len, embed_dim * 4)); // 27
    let act = node!("ReLU(FF1)", OpKind::ReLU, vec![ff1], (seq_len, embed_dim * 4));     // 28

    let w2  = node!("W2 (FF)", OpKind::Input, vec![], (embed_dim * 4, embed_dim));       // 29
    let ff2 = node!("FF2 = ReLU @ W2", OpKind::MatMul, vec![act, w2], (seq_len, embed_dim)); // 30

    // Residual add + LayerNorm
    let res2 = node!("ResAdd2 = LN1 + FF2", OpKind::ElemAdd, vec![ln1, ff2], (seq_len, embed_dim)); // 31
    let _out = node!("Output = LayerNorm(ResAdd2)", OpKind::LayerNorm, vec![res2], (seq_len, embed_dim)); // 32

    ComputeDAG {
        name: format!("Transformer Layer (2-head, {}x{})", seq_len, embed_dim),
        nodes,
    }
}

// ═══════════════════════════════════════════════════
// DagTracker — runtime dependency tracking
// ═══════════════════════════════════════════════════

/// Tracks which DAG nodes are ready to execute at runtime.
///
/// Thread-safe: multiple workers call `mark_complete` concurrently.
pub struct DagTracker {
    /// Number of unresolved dependencies for each node.
    /// A node is ready when its in-degree reaches 0.
    in_degree: Vec<AtomicUsize>,
    /// Successor list: successors[i] = list of nodes that depend on node i.
    successors: Vec<Vec<usize>>,
    /// Whether each node has been completed.
    completed: Vec<AtomicBool>,
    /// Total number of nodes.
    num_nodes: usize,
    /// Number of nodes completed so far.
    completed_count: AtomicUsize,
}

impl DagTracker {
    /// Build a tracker from a DAG definition.
    ///
    /// Pre-computes in-degrees and the successor adjacency list.
    pub fn new(dag: &ComputeDAG) -> Self {
        let n = dag.nodes.len();

        // 1. In-degree per node = number of declared dependencies.
        let in_degree: Vec<AtomicUsize> = dag
            .nodes
            .iter()
            .map(|node| AtomicUsize::new(node.deps.len()))
            .collect();

        // 2. Successor adjacency list: invert the deps relation.
        let mut successors: Vec<Vec<usize>> = (0..n).map(|_| Vec::new()).collect();
        for node in &dag.nodes {
            for &dep in &node.deps {
                successors[dep].push(node.id);
            }
        }

        // 3. Completion flags + counter.
        let completed: Vec<AtomicBool> = (0..n).map(|_| AtomicBool::new(false)).collect();
        let completed_count = AtomicUsize::new(0);

        Self {
            in_degree,
            successors,
            completed,
            num_nodes: n,
            completed_count,
        }
    }

    /// Return all node IDs whose in-degree is currently 0.
    ///
    /// This is called once at the start to seed the workers' deques.
    pub fn get_ready_nodes(&self) -> Vec<usize> {
        self.in_degree
            .iter()
            .enumerate()
            .filter(|(_, d)| d.load(Ordering::Acquire) == 0)
            .map(|(i, _)| i)
            .collect()
    }

    /// Mark a node as complete. Decrement the in-degree of all its
    /// successors. Return the list of successors that just became
    /// ready (in-degree dropped to 0).
    ///
    /// # Thread Safety
    /// Multiple workers may call this concurrently for different nodes.
    /// The AtomicUsize::fetch_sub ensures correctness without locks.
    pub fn mark_complete(&self, node_id: usize) -> Vec<usize> {
        // 1. Mark this node done.
        self.completed[node_id].store(true, Ordering::Release);
        self.completed_count.fetch_add(1, Ordering::AcqRel);

        // 2. Decrement each successor's in-degree. fetch_sub returns
        //    the *previous* value, so prev == 1 means we just took
        //    the counter to 0 → that successor is newly ready.
        let mut newly_ready = Vec::new();
        for &succ in &self.successors[node_id] {
            let prev = self.in_degree[succ].fetch_sub(1, Ordering::AcqRel);
            if prev == 1 {
                newly_ready.push(succ);
            }
        }
        newly_ready
    }

    /// Returns true when every node in the DAG has been completed.
    pub fn all_complete(&self) -> bool {
        self.completed_count.load(Ordering::Acquire) == self.num_nodes
    }

    /// Returns the total number of nodes.
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_diamond_ready_nodes() {
        let dag = build_diamond_dag(4, 4);
        let tracker = DagTracker::new(&dag);
        let ready = tracker.get_ready_nodes();
        assert_eq!(ready, vec![0], "Only the input node should be initially ready");
    }

    #[test]
    fn test_diamond_execution_order() {
        let dag = build_diamond_dag(4, 4);
        let tracker = DagTracker::new(&dag);

        // Complete node 0 (input)
        let newly_ready = tracker.mark_complete(0);
        let mut sorted = newly_ready.clone();
        sorted.sort();
        assert_eq!(sorted, vec![1, 2], "B and C should become ready after A");

        // Complete node 1 (B)
        let ready_after_b = tracker.mark_complete(1);
        assert!(ready_after_b.is_empty(), "D needs both B and C");

        // Complete node 2 (C)
        let ready_after_c = tracker.mark_complete(2);
        assert_eq!(ready_after_c, vec![3], "D should become ready after both B and C");

        // Complete node 3 (D)
        tracker.mark_complete(3);
        assert!(tracker.all_complete());
    }

    #[test]
    fn test_wide_fan_ready_nodes() {
        let dag = build_wide_fan_dag(8, 4, 4);
        let tracker = DagTracker::new(&dag);
        let ready = tracker.get_ready_nodes();
        assert_eq!(ready, vec![0]);
    }

    #[test]
    fn test_wide_fan_parallelism() {
        let dag = build_wide_fan_dag(4, 4, 4);
        let tracker = DagTracker::new(&dag);

        let newly_ready = tracker.mark_complete(0);
        let mut sorted = newly_ready.clone();
        sorted.sort();
        assert_eq!(sorted, vec![1, 2, 3, 4], "All fan nodes should become ready");
    }

    #[test]
    fn test_transformer_dag_structure() {
        let dag = build_transformer_layer_dag(8, 16);
        assert_eq!(dag.nodes.len(), 33);

        let tracker = DagTracker::new(&dag);
        let ready = tracker.get_ready_nodes();
        // Input nodes: X, Wq0, Wk0, Wv0, Wq1, Wk1, Wv1, Wo, W1, W2
        assert_eq!(ready.len(), 10, "Should have 10 input/weight nodes ready");
    }
}
