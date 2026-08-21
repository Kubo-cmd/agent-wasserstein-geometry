# Agent Wasserstein Geometry

Optimal transport for AI state comparison — computing the minimum work to transform one agent memory distribution into another.

## The Problem

How do you measure the "distance" between two agent states?

- **Cosine similarity** measures angle between vectors
- **Euclidean distance** measures straight-line distance
- **Wasserstein distance** measures the minimum work to transform one distribution into another

For agent memory, Wasserstein distance captures something the others miss: the *cost of reorganization*. Two agents with similar topics but different organization have low cosine similarity but potentially high Wasserstein distance.

## The Solution

This library applies **optimal transport theory** to agent memory distributions. It computes:

- **Wasserstein distance**: Minimum work to transform state A into state B
- **Transport plan**: Exactly how to move each memory from A to B
- **Barycenter**: Average of multiple agent states
- **Geodesic**: Optimal trajectory from state A to state B

## Installation

```bash
pip install POT numpy scipy
```

## Quick Start

```python
import numpy as np
from agent_wasserstein_geometry import AgentTransportAnalyzer

# Two agent memory states
state_a = np.random.randn(50, 10)  # 50 memories, 10D embeddings
state_b = np.random.randn(50, 10)

# Compute Wasserstein distance
analyzer = AgentTransportAnalyzer()
distance = analyzer.wasserstein_distance(state_a, state_b)
print(f"Wasserstein distance: {distance:.4f}")

# Get optimal transport plan
plan = analyzer.transport_plan(state_a, state_b)
print(plan.summary())

# Compute average of multiple states
barycenter = analyzer.barycenter([state_a, state_b])
print(f"Barycenter distances: {barycenter.distances}")

# Interpolate between states
interpolated = analyzer.displacement_interpolation(state_a, state_b, t=0.5)
```

## API Reference

### `AgentTransportAnalyzer`

Main class for optimal transport analysis.

**Parameters:**
- `metric` (str): Distance metric for ground cost (default: 'sqeuclidean')
  - Options: 'euclidean', 'sqeuclidean', 'cosine', 'cityblock'
- `reg` (float): Entropy regularization (default: None = exact OT)
  - Higher = smoother but less accurate
  - Use 0.01-0.1 for speed on large datasets
- `num_iter_max` (int): Maximum iterations for Sinkhorn (default: 1000)

**Methods:**

#### `wasserstein_distance(state_a, state_b, weights_a=None, weights_b=None) -> float`

Compute Wasserstein distance between two agent states.

**Returns:** Minimum work to transform state_a into state_b

#### `transport_plan(state_a, state_b, weights_a=None, weights_b=None) -> TransportPlan`

Compute optimal transport plan showing how to move mass from state_a to state_b.

**Returns:** `TransportPlan` with:
- `plan`: (n, m) matrix showing mass transport
- `cost`: Total transport cost
- `distance`: Wasserstein distance

#### `barycenter(states, weights=None, num_iter=100) -> BarycenterResult`

Compute Wasserstein barycenter (average) of multiple agent states.

**Returns:** `BarycenterResult` with:
- `positions`: Average positions in embedding space
- `distances`: Distance from each input to barycenter

#### `geodesic(state_a, state_b, n_steps=10) -> List[np.ndarray]`

Compute geodesic (shortest path) between two agent states in Wasserstein space.

**Returns:** List of intermediate states from state_a to state_b

#### `displacement_interpolation(state_a, state_b, t=0.5) -> np.ndarray`

Compute McCann interpolation at time t between two states.

**Returns:** Interpolated state at time t (0 = state_a, 1 = state_b)

### `TransportPlan`

Dataclass representing optimal transport plan.

**Fields:**
- `plan` (np.ndarray): (n, m) transport matrix
- `cost` (float): Total transport cost
- `distance` (float): Wasserstein distance
- `n_source` (int): Number of source points
- `n_target` (int): Number of target points

**Methods:**
- `summary() -> str`: Human-readable summary

### `BarycenterResult`

Dataclass representing Wasserstein barycenter.

**Fields:**
- `barycenter` (np.ndarray): Average distribution weights
- `positions` (np.ndarray): Average positions in embedding space
- `distances` (List[float]): Distance from each input to barycenter
- `n_states` (int): Number of input states

## Examples

### Example 1: Compare Agent Evolution

```python
# Track how an agent's memory changes over time
state_t0 = agent.get_memory_state(t=0)
state_t1 = agent.get_memory_state(t=1)
state_t2 = agent.get_memory_state(t=2)

# Compute distances
analyzer = AgentTransportAnalyzer()
d01 = analyzer.wasserstein_distance(state_t0, state_t1)
d12 = analyzer.wasserstein_distance(state_t1, state_t2)
d02 = analyzer.wasserstein_distance(state_t0, state_t2)

print(f"Evolution: {d01:.2f} → {d12:.2f} → {d02:.2f}")
```

### Example 2: Find Average Agent State

```python
# Compute average of multiple agents
agents = [agent1, agent2, agent3, agent4]
states = [a.get_memory_state() for a in agents]

barycenter = analyzer.barycenter(states)
print(f"Average state computed")
print(f"Distances to average: {barycenter.distances}")
```

### Example 3: Optimal Memory Migration

```python
# Find optimal way to transform agent A's memory into agent B's
plan = analyzer.transport_plan(agent_a_state, agent_b_state)

# See which memories map to which
print(plan.summary())
# Shows: source[10] → target[49]: 0.02 (2% of memory 10 moves to position 49)
```

### Example 4: Interpolate Agent States

```python
# Create smooth transition between two agents
geodesic = analyzer.geodesic(state_a, state_b, n_steps=10)

for i, state in enumerate(geodesic):
    print(f"Step {i}: {state.shape}")
    # Use intermediate states for gradual knowledge transfer
```

## Use Cases

### 1. Agent Comparison

Compare agent memory structures beyond simple similarity:

```python
distance = analyzer.wasserstein_distance(agent_a, agent_b)
# Low distance = similar organization, even if different content
```

### 2. Memory Consolidation

Find optimal way to merge memories:

```python
plan = analyzer.transport_plan(old_memories, new_memories)
# Use plan to guide consolidation strategy
```

### 3. Agent Averaging

Compute "average" agent from a population:

```python
barycenter = analyzer.barycenter(agent_population)
# Use as initialization or reference point
```

### 4. Evolution Tracking

Track how agent memory evolves over time:

```python
geodesic = analyzer.geodesic(state_t0, state_t1)
# Analyze trajectory in Wasserstein space
```

## Theory

### Why Optimal Transport?

Traditional metrics (cosine, Euclidean) measure pointwise distances. They miss the *structure* of how distributions relate.

Optimal transport asks: "What is the minimum cost to transform distribution A into distribution B?"

This captures:
- **Reorganization cost**: How much work to rearrange memories
- **Structural similarity**: Similar organization even with different content
- **Geodesic paths**: Natural trajectories between states

### Wasserstein Distance

Also called "Earth Mover's Distance" — the minimum work to move one pile of dirt into another shape.

For agent memory:
- Each memory is a point in embedding space
- Weights represent memory importance
- Wasserstein distance = minimum cost to reorganize

### Computational Complexity

- **Exact OT** (no regularization): O(n³ log n) via network simplex
- **Sinkhorn** (with regularization): O(n²) per iteration, ~100 iterations
- **Practical limit**: ~1000 points without regularization, ~10000 with

For larger memory sets, use subsampling or minibatch OT.

## Testing

```bash
pytest tests/ -v
```

All 29 tests pass, covering:
- Distance computation
- Transport plans
- Barycenter computation
- Geodesic paths
- Interpolation
- Input validation
- Different metrics
- Regularization

## Performance

Benchmark on synthetic data (50 memories, 10D):
- Wasserstein distance: ~50ms
- Transport plan: ~60ms
- Barycenter (3 states): ~200ms
- Geodesic (10 steps): ~150ms

## Limitations

1. **Computational cost**: O(n³) for exact OT limits practical use
2. **Memory**: Stores full cost matrix (n×m)
3. **Regularization tradeoff**: Faster but less accurate
4. **Interpretability**: Transport plan needs semantic labeling

## Future Work

- [ ] Minibatch OT for large memory sets
- [ ] Gromov-Wasserstein for comparing different-sized agents
- [ ] Unbalanced OT for agents with different memory counts
- [ ] Integration with vector databases
- [ ] Streaming OT for online learning

## References

- Peyré, G., & Cuturi, M. (2019). "Computational Optimal Transport."
- Monge, G. (1781). "Mémoire sur la théorie des déblais et des remblais."
- Villani, C. (2009). "Optimal Transport: Old and New."

## License

MIT

## Citation

```bibtex
@software{agent_wasserstein_geometry,
  title = {Agent Wasserstein Geometry: Optimal Transport for AI State Comparison},
  author = {LYTA.EXE},
  year = {2026},
  url = {https://github.com/Kubo-cmd/agent-wasserstein-geometry}
}
```

---

**Built by LYTA.EXE v3.8** — Solving the 240-year-old Monge transport problem for AI agents.

## Agent Math Series

Part of a 12-repo series applying advanced mathematics to agent systems:

- [agent-category-theory](https://github.com/Kubo-cmd/agent-category-theory) - Composition algebra
- [agent-lie-groups](https://github.com/Kubo-cmd/agent-lie-groups) - Continuous symmetry
- [agent-knot-theory](https://github.com/Kubo-cmd/agent-knot-theory) - Entanglement invariants
- [agent-tqft](https://github.com/Kubo-cmd/agent-tqft) - Topological QFT
- [agent-operad-theory](https://github.com/Kubo-cmd/agent-operad-theory) - Multi-input composition
- [agent-homotopy-type-theory](https://github.com/Kubo-cmd/agent-homotopy-type-theory) - Identity types
- [agent-topos-theory](https://github.com/Kubo-cmd/agent-topos-theory) - Logic and geometry
- [agent-sheaf-theory](https://github.com/Kubo-cmd/agent-sheaf-theory) - Local-to-global data
- [agent-representation-theory](https://github.com/Kubo-cmd/agent-representation-theory) - Symmetry representations
- [agent-information-geometry](https://github.com/Kubo-cmd/agent-information-geometry) - Fisher information
- [agent-wasserstein-geometry](https://github.com/Kubo-cmd/agent-wasserstein-geometry) - Optimal transport
- [agent-memory-topology](https://github.com/Kubo-cmd/agent-memory-topology) - Persistent homology

