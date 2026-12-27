#!/usr/bin/env python3
"""
Agent Wasserstein Geometry — Optimal transport for AI state comparison.

Computes discrete optimal-transport objectives between empirical agent-state
distributions and exposes their transport couplings.

Why this matters:
- Cosine similarity measures angle between vectors
- Euclidean distance measures straight-line distance
- Wasserstein distance measures the MINIMUM WORK to transform one distribution into another

For agent memory:
- Two agents with similar topics but different organization have low cosine but HIGH Wasserstein
- Agent evolution traces a geodesic in Wasserstein space
- Memory consolidation = optimal transport plan

Usage:
    from agent_wasserstein_geometry import AgentTransportAnalyzer

    analyzer = AgentTransportAnalyzer()
    distance = analyzer.wasserstein_distance(state_a, state_b)
    plan = analyzer.transport_plan(state_a, state_b)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple, cast

import numpy as np
import ot
from scipy.spatial.distance import cdist

GroundMetric = Literal["euclidean", "sqeuclidean", "cosine", "cityblock"]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class TransportPlan:
    """Optimal transport plan between two agent states."""

    plan: np.ndarray  # (n, m) matrix: how much mass moves from i to j
    cost: float  # Total transport cost
    distance: float  # Wasserstein distance for Euclidean ground geometry
    n_source: int
    n_target: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        """Human-readable summary of transport plan."""
        lines = [f"Transport Plan ({self.n_source} → {self.n_target})"]
        lines.append("=" * 60)
        lines.append(f"  Transport distance: {self.distance:.4f}")
        lines.append(f"  Total cost: {self.cost:.4f}")
        lines.append(f"  Non-zero transports: {np.count_nonzero(self.plan > 1e-6)}")

        # Find top transports
        flat_indices = np.argsort(self.plan.ravel())[::-1]
        top_k = min(5, len(flat_indices))
        lines.append(f"\nTop {top_k} transports:")
        for i in range(top_k):
            idx = flat_indices[i]
            src = idx // self.n_target
            tgt = idx % self.n_target
            mass = self.plan[src, tgt]
            if mass > 1e-6:
                lines.append(f"  {i + 1}. source[{src}] → target[{tgt}]: {mass:.4f}")

        return "\n".join(lines)


@dataclass
class BarycenterResult:
    """Wasserstein barycenter (average) of multiple agent states."""

    barycenter: np.ndarray  # Mass assigned to each barycenter support point
    positions: np.ndarray  # Barycenter support points in embedding space
    distances: List[float]  # Wasserstein distance from each input to barycenter
    n_states: int
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InterpolatedState:
    """Weighted support of a discrete displacement interpolation."""

    positions: np.ndarray
    weights: np.ndarray
    t: float

    @property
    def shape(self) -> Tuple[int, ...]:
        """Expose the support shape for compatibility with array callers."""
        return self.positions.shape

    @property
    def ndim(self) -> int:
        """Return the number of support-position dimensions."""
        return self.positions.ndim

    def __len__(self) -> int:
        """Return the number of support points."""
        return len(self.positions)

    def __getitem__(self, key: Any) -> Any:
        """Index support positions without discarding stored weights."""
        return self.positions[key]

    def __array__(
        self,
        dtype: Optional[np.dtype] = None,
        copy: Optional[bool] = None,
    ) -> np.ndarray:
        """Convert to support positions when NumPy requests an array."""
        if copy is None:
            return np.asarray(self.positions, dtype=dtype)
        return np.array(self.positions, dtype=dtype, copy=copy)


# ---------------------------------------------------------------------------
# Core analyzer
# ---------------------------------------------------------------------------


class AgentTransportAnalyzer:
    """Analyze agent state transformations using optimal transport.

    Computes Wasserstein distances and optimal transport plans between
    agent memory distributions. Enables comparison of agent states,
    tracking of evolution, and computation of average states.

    Args:
        metric: Distance metric for ground cost (default 'sqeuclidean').
                Options: 'euclidean', 'sqeuclidean', 'cosine', 'cityblock'
        reg: Entropy regularization parameter (default None = exact OT).
             Higher = smoother but less accurate. Use 0.01-0.1 for speed.
        num_iter_max: Maximum iterations for Sinkhorn (default 1000).

    Example:
        >>> analyzer = AgentTransportAnalyzer()
        >>> distance = analyzer.wasserstein_distance(state_a, state_b)
        >>> plan = analyzer.transport_plan(state_a, state_b)
        >>> print(plan.summary())
    """

    def __init__(
        self,
        metric: str = "sqeuclidean",
        reg: Optional[float] = None,
        num_iter_max: int = 1000,
    ) -> None:
        if metric not in ("euclidean", "sqeuclidean", "cosine", "cityblock"):
            raise ValueError(f"Unknown metric: {metric}")
        if reg is not None and (not np.isfinite(reg) or reg <= 0):
            raise ValueError(f"reg must be positive, got {reg}")
        if not isinstance(num_iter_max, int) or num_iter_max <= 0:
            raise ValueError(
                f"num_iter_max must be a positive integer, got {num_iter_max}"
            )

        self.metric: GroundMetric = cast(GroundMetric, metric)
        self.reg = reg
        self.num_iter_max = num_iter_max

    def wasserstein_distance(
        self,
        state_a: np.ndarray,
        state_b: np.ndarray,
        weights_a: Optional[np.ndarray] = None,
        weights_b: Optional[np.ndarray] = None,
    ) -> float:
        """Compute Wasserstein distance between two agent states.

        Args:
            state_a: First state (n_samples, embedding_dim) or (n_samples,) for 1D.
            state_b: Second state (m_samples, embedding_dim) or (m_samples,) for 1D.
            weights_a: Optional weights for state_a (must sum to 1).
            weights_b: Optional weights for state_b (must sum to 1).

        Returns:
            Wasserstein distance. Squared-Euclidean ground costs are converted
            from the transport objective to 2-Wasserstein distance.

        Raises:
            ValueError: If inputs are invalid.
        """
        state_a = self._validate_state(state_a)
        state_b = self._validate_state(state_b)
        self._validate_ground_metric_inputs(state_a, state_b)

        # Compute cost matrix
        M = np.asarray(cdist(state_a, state_b, metric=self.metric), dtype=np.float64)
        self._validate_cost_matrix(M)

        # Uniform weights if not provided
        if weights_a is None:
            weights_a = np.ones(len(state_a)) / len(state_a)
        if weights_b is None:
            weights_b = np.ones(len(state_b)) / len(state_b)

        weights_a = self._validate_weights(weights_a, len(state_a))
        weights_b = self._validate_weights(weights_b, len(state_b))

        if (
            self.reg is None
            and np.array_equal(state_a, state_b)
            and np.array_equal(weights_a, weights_b)
        ):
            return 0.0

        plan = self._compute_coupling(M, weights_a, weights_b)
        objective = float(np.sum(plan * M))
        return self._objective_to_distance(objective)

    def transport_plan(
        self,
        state_a: np.ndarray,
        state_b: np.ndarray,
        weights_a: Optional[np.ndarray] = None,
        weights_b: Optional[np.ndarray] = None,
    ) -> TransportPlan:
        """Compute optimal transport plan between two agent states.

        With exact OT, the transport plan minimizes total ground cost. With
        regularization, it is the entropy-regularized Sinkhorn coupling.

        Args:
            state_a: First state (n_samples, embedding_dim).
            state_b: Second state (m_samples, embedding_dim).
            weights_a: Optional weights for state_a.
            weights_b: Optional weights for state_b.

        Returns:
            TransportPlan with the optimal coupling matrix.

        Raises:
            ValueError: If inputs are invalid.
        """
        state_a = self._validate_state(state_a)
        state_b = self._validate_state(state_b)
        self._validate_ground_metric_inputs(state_a, state_b)

        # Compute cost matrix
        M = np.asarray(cdist(state_a, state_b, metric=self.metric), dtype=np.float64)
        self._validate_cost_matrix(M)

        # Uniform weights if not provided
        if weights_a is None:
            weights_a = np.ones(len(state_a)) / len(state_a)
        if weights_b is None:
            weights_b = np.ones(len(state_b)) / len(state_b)

        weights_a = self._validate_weights(weights_a, len(state_a))
        weights_b = self._validate_weights(weights_b, len(state_b))

        plan = self._compute_coupling(M, weights_a, weights_b)
        cost = float(np.sum(plan * M))
        distance = self._objective_to_distance(cost)

        return TransportPlan(
            plan=plan,
            cost=cost,
            distance=distance,
            n_source=len(state_a),
            n_target=len(state_b),
        )

    def barycenter(
        self,
        states: List[np.ndarray],
        weights: Optional[np.ndarray] = None,
        num_iter: int = 100,
        n_support: Optional[int] = None,
    ) -> BarycenterResult:
        """Compute Wasserstein barycenter (average) of multiple agent states.

        The free-support solver numerically seeks an average state minimizing
        the weighted sum of squared 2-Wasserstein distances.

        Args:
            states: List of agent states (each n_samples, embedding_dim).
            weights: Optional weights for each state (must sum to 1).
            num_iter: Number of iterations for barycenter computation.
            n_support: Number of barycenter support points. Defaults to the
                largest input support size.

        Returns:
            BarycenterResult with the average state and distances.

        Raises:
            ValueError: If inputs are invalid or states have different dimensions.
        """
        if len(states) < 2:
            raise ValueError(f"Need at least 2 states, got {len(states)}")
        if self.metric != "sqeuclidean":
            raise ValueError("Wasserstein barycenters require metric='sqeuclidean'")
        if self.reg is not None:
            raise ValueError("Wasserstein barycenters require exact OT (reg=None)")
        if not isinstance(num_iter, int) or num_iter <= 0:
            raise ValueError(f"num_iter must be a positive integer, got {num_iter}")

        validated_states = [self._validate_state(state) for state in states]
        dim = validated_states[0].shape[1]
        for i, state in enumerate(validated_states):
            if state.shape[1] != dim:
                raise ValueError(
                    f"State {i} has dimension {state.shape[1]}, expected {dim}"
                )

        # Uniform weights if not provided
        if weights is None:
            weights = np.ones(len(states)) / len(states)
        weights = self._validate_weights(weights, len(states))

        if n_support is None:
            n_support = max(len(state) for state in validated_states)
        if not isinstance(n_support, int) or n_support <= 0:
            raise ValueError(f"n_support must be a positive integer, got {n_support}")

        n_samples = n_support
        barycenter_weights = np.ones(n_samples, dtype=np.float64) / n_samples
        measure_weights = [
            np.ones(len(state), dtype=np.float64) / len(state)
            for state in validated_states
        ]
        initial_positions = self._initial_barycenter_support(
            validated_states, n_samples
        )
        barycenter_output = ot.lp.free_support_barycenter(
            measures_locations=validated_states,
            measures_weights=measure_weights,
            X_init=initial_positions,
            b=barycenter_weights,
            weights=weights,
            numItermax=num_iter,
            log=True,
        )
        if not isinstance(barycenter_output, tuple) or len(barycenter_output) != 2:
            raise RuntimeError("barycenter solver returned an invalid result")
        positions_output, solver_log = barycenter_output
        displacements = np.asarray(
            solver_log.get("displacement_square_norms", []), dtype=np.float64
        )
        if (
            displacements.size == 0
            or not np.isfinite(displacements[-1])
            or displacements[-1] > 1e-7
        ):
            raise RuntimeError("barycenter solver did not converge")

        barycenter_positions = np.asarray(positions_output, dtype=np.float64)
        if (
            barycenter_positions.shape != (n_samples, dim)
            or not np.isfinite(barycenter_positions).all()
        ):
            raise RuntimeError("barycenter solver returned an invalid result")

        # Compute distances from each state to barycenter
        distances = []
        for state, state_weights in zip(validated_states, measure_weights):
            d = self.wasserstein_distance(
                state,
                barycenter_positions,
                state_weights,
                barycenter_weights,
            )
            distances.append(d)

        return BarycenterResult(
            barycenter=barycenter_weights,
            positions=barycenter_positions,
            distances=distances,
            n_states=len(states),
            metadata={
                "state_weights": weights.copy(),
                "support_size": n_samples,
                "num_iter_max": num_iter,
                "iterations": int(displacements.size),
            },
        )

    def geodesic(
        self,
        state_a: np.ndarray,
        state_b: np.ndarray,
        n_steps: int = 10,
        weights_a: Optional[np.ndarray] = None,
        weights_b: Optional[np.ndarray] = None,
    ) -> List[InterpolatedState]:
        """Compute geodesic (shortest path) between two agent states.

        For exact quadratic transport, the geodesic is the displacement path
        induced by an optimal coupling.

        Args:
            state_a: Starting state.
            state_b: Target state.
            n_steps: Number of intermediate steps.

        Returns:
            List of n_steps+2 weighted states (including start and end).
        """
        if not isinstance(n_steps, int) or n_steps < 0:
            raise ValueError(f"n_steps must be a non-negative integer, got {n_steps}")
        if self.metric != "sqeuclidean":
            raise ValueError("Displacement geodesics require metric='sqeuclidean'")
        if self.reg is not None:
            raise ValueError("Displacement geodesics require exact OT (reg=None)")

        state_a = self._validate_state(state_a)
        state_b = self._validate_state(state_b)
        if state_a.shape[1] != state_b.shape[1]:
            raise ValueError("states must have the same embedding dimension")
        weights_a = self._uniform_or_validated_weights(weights_a, len(state_a))
        weights_b = self._uniform_or_validated_weights(weights_b, len(state_b))

        plan = self.transport_plan(state_a, state_b, weights_a, weights_b)

        return [
            self._interpolate_plan(
                state_a, state_b, plan.plan, float(t), weights_a, weights_b
            )
            for t in np.linspace(0, 1, n_steps + 2)
        ]

    def displacement_interpolation(
        self,
        state_a: np.ndarray,
        state_b: np.ndarray,
        t: float = 0.5,
        weights_a: Optional[np.ndarray] = None,
        weights_b: Optional[np.ndarray] = None,
    ) -> InterpolatedState:
        """Compute McCann interpolation at time t between two states.

        Args:
            state_a: Starting state.
            state_b: Target state.
            t: Interpolation parameter (0 = state_a, 1 = state_b).

        Returns:
            Weighted support of the exact discrete interpolation at time t.
        """
        if not 0 <= t <= 1:
            raise ValueError(f"t must be in [0, 1], got {t}")
        if self.metric != "sqeuclidean":
            raise ValueError("Displacement interpolation requires metric='sqeuclidean'")
        if self.reg is not None:
            raise ValueError("Displacement interpolation requires exact OT (reg=None)")

        state_a = self._validate_state(state_a)
        state_b = self._validate_state(state_b)
        if state_a.shape[1] != state_b.shape[1]:
            raise ValueError("states must have the same embedding dimension")
        weights_a = self._uniform_or_validated_weights(weights_a, len(state_a))
        weights_b = self._uniform_or_validated_weights(weights_b, len(state_b))

        plan = self.transport_plan(state_a, state_b, weights_a, weights_b)
        return self._interpolate_plan(
            state_a, state_b, plan.plan, t, weights_a, weights_b
        )

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    def _validate_cost_matrix(self, cost: np.ndarray) -> None:
        """Reject undefined ground costs before calling an OT solver."""
        if not np.isfinite(cost).all():
            detail = (
                " Cosine distance requires every state vector to have non-zero norm."
                if self.metric == "cosine"
                else ""
            )
            raise ValueError(f"ground cost matrix contains non-finite values.{detail}")

    def _validate_ground_metric_inputs(
        self,
        state_a: np.ndarray,
        state_b: np.ndarray,
    ) -> None:
        """Reject vectors for which the configured ground metric is undefined."""
        if self.metric != "cosine":
            return
        threshold = np.finfo(np.float64).tiny
        if (np.linalg.norm(state_a, axis=1) <= threshold).any() or (
            np.linalg.norm(state_b, axis=1) <= threshold
        ).any():
            raise ValueError(
                "cosine distance requires every state vector to have non-zero norm"
            )

    def _compute_coupling(
        self,
        cost: np.ndarray,
        weights_a: np.ndarray,
        weights_b: np.ndarray,
    ) -> np.ndarray:
        """Compute a coupling and reject solver failure or non-convergence."""
        if self.reg is None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                plan_output, log = ot.emd(
                    weights_a,
                    weights_b,
                    cost,
                    numItermax=self.num_iter_max,
                    log=True,
                )
            if log.get("warning") is not None:
                raise RuntimeError(
                    f"transport solver did not converge: {log['warning']}"
                )
            plan = np.asarray(plan_output, dtype=np.float64)
        else:
            active_a = weights_a > 0.0
            active_b = weights_b > 0.0
            active_cost = cost[np.ix_(active_a, active_b)]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                plan_output, log = ot.sinkhorn(
                    weights_a[active_a],
                    weights_b[active_b],
                    active_cost,
                    reg=self.reg,
                    method="sinkhorn_epsilon_scaling",
                    numItermax=self.num_iter_max,
                    warn=False,
                    log=True,
                )
            active_plan = np.asarray(plan_output, dtype=np.float64)
            self._validate_coupling(
                active_plan,
                weights_a[active_a],
                weights_b[active_b],
            )
            errors = np.asarray(log.get("err", []), dtype=np.float64)
            if errors.size == 0 or not np.isfinite(errors[-1]) or errors[-1] > 1e-7:
                raise RuntimeError("transport solver did not converge")
            plan = np.zeros_like(cost, dtype=np.float64)
            plan[np.ix_(active_a, active_b)] = active_plan

        self._validate_coupling(plan, weights_a, weights_b)
        return plan

    def _objective_to_distance(self, objective: float) -> float:
        """Convert a non-negative transport objective to the public distance."""
        if -10.0 * np.finfo(np.float64).eps <= objective < 0.0:
            objective = 0.0
        elif objective < 0.0:
            raise RuntimeError("transport solver returned a negative objective")
        if self.metric == "sqeuclidean":
            return float(np.sqrt(objective))
        return objective

    @staticmethod
    def _validate_coupling(
        plan: np.ndarray,
        weights_a: np.ndarray,
        weights_b: np.ndarray,
    ) -> None:
        """Fail closed when a numerical solver does not return a coupling."""
        if not np.isfinite(plan).all() or (plan < -1e-12).any():
            raise RuntimeError("transport solver returned an invalid coupling")
        if not np.allclose(plan.sum(axis=1), weights_a, atol=1e-7, rtol=1e-7):
            raise RuntimeError("transport solver did not preserve source marginal")
        if not np.allclose(plan.sum(axis=0), weights_b, atol=1e-7, rtol=1e-7):
            raise RuntimeError("transport solver did not preserve target marginal")

    def _uniform_or_validated_weights(
        self,
        weights: Optional[np.ndarray],
        n: int,
    ) -> np.ndarray:
        """Return normalized user weights or a uniform distribution."""
        if weights is None:
            return np.ones(n, dtype=np.float64) / n
        return self._validate_weights(weights, n)

    @staticmethod
    def _initial_barycenter_support(
        states: List[np.ndarray],
        n_support: int,
    ) -> np.ndarray:
        """Choose deterministic, input-order-independent initial support."""
        pooled = np.vstack(states)
        order = np.lexsort(
            tuple(pooled[:, i] for i in reversed(range(pooled.shape[1])))
        )
        sorted_points = pooled[order]
        indices = np.rint(np.linspace(0, len(sorted_points) - 1, n_support)).astype(int)
        return sorted_points[indices].copy()

    @staticmethod
    def _interpolate_plan(
        state_a: np.ndarray,
        state_b: np.ndarray,
        plan: np.ndarray,
        t: float,
        weights_a: np.ndarray,
        weights_b: np.ndarray,
    ) -> InterpolatedState:
        """Push an optimal coupling through the linear interpolation map."""
        if t == 0.0:
            return InterpolatedState(state_a.copy(), weights_a.copy(), t)
        if t == 1.0:
            return InterpolatedState(state_b.copy(), weights_b.copy(), t)

        source, target = np.nonzero(plan > 0)
        masses = plan[source, target]
        masses = masses / masses.sum()
        positions = (1.0 - t) * state_a[source] + t * state_b[target]
        return InterpolatedState(positions=positions, weights=masses, t=t)

    def _validate_state(self, state: np.ndarray) -> np.ndarray:
        """Validate and convert agent state to numpy array."""
        if state is None or len(state) == 0:
            raise ValueError("state cannot be empty")

        state = np.array(state, dtype=np.float64)

        if state.ndim == 1:
            state = state.reshape(-1, 1)
        elif state.ndim != 2:
            raise ValueError(f"state must be 1D or 2D array, got shape {state.shape}")

        if not np.isfinite(state).all():
            raise ValueError("state contains non-finite values (NaN or Inf)")

        return state

    def _validate_weights(self, weights: np.ndarray, n: int) -> np.ndarray:
        """Validate and normalize weights."""
        weights = np.array(weights, dtype=np.float64)

        if len(weights) != n:
            raise ValueError(f"weights length {len(weights)} != state length {n}")

        if not np.isfinite(weights).all():
            raise ValueError("weights contain non-finite values")

        if (weights < 0).any():
            raise ValueError("weights must be non-negative")

        # Scale before summing so valid finite weights near float64 limits do
        # not overflow during normalization.
        scale = weights.max()
        if scale <= 0:
            raise ValueError("weights must sum to positive value")
        scaled_weights = weights / scale
        return scaled_weights / scaled_weights.sum()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI entry point for testing."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Analyze agent state transformations using optimal transport",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo with synthetic data",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="sqeuclidean",
        choices=["euclidean", "sqeuclidean", "cosine", "cityblock"],
        help="Distance metric (default: sqeuclidean)",
    )
    parser.add_argument(
        "--reg",
        type=float,
        default=None,
        help="Entropy regularization (default: None = exact OT)",
    )
    args = parser.parse_args()

    if args.demo:
        print("Running demo with synthetic agent states...\n")

        # Generate synthetic data: two agent states
        np.random.seed(42)
        n_memories = 50
        dim = 10

        # State A: clustered around [5, 0, 0, ...]
        state_a = np.random.randn(n_memories, dim) + np.array([5] + [0] * (dim - 1))

        # State B: clustered around [0, 5, 0, ...]
        state_b = np.random.randn(n_memories, dim) + np.array([0, 5] + [0] * (dim - 2))

        print(f"Generated 2 agent states ({n_memories} memories each, {dim}D)")
        print()

        # Analyze
        analyzer = AgentTransportAnalyzer(metric=args.metric, reg=args.reg)

        # Transport distance
        distance = analyzer.wasserstein_distance(state_a, state_b)
        print(f"Transport distance: {distance:.4f}")
        print()

        # Transport plan
        plan = analyzer.transport_plan(state_a, state_b)
        print(plan.summary())
        print()

        if args.metric == "sqeuclidean" and args.reg is None:
            geodesic = analyzer.geodesic(state_a, state_b, n_steps=5)
            print(f"Geodesic path: {len(geodesic)} states")
            for i, state in enumerate(geodesic):
                print(f"  Step {i}: shape {state.shape}")
            print()

            interpolated = analyzer.displacement_interpolation(state_a, state_b, t=0.5)
            print(f"Interpolated state at t=0.5: shape {interpolated.shape}")
        else:
            print(
                "Geodesic and displacement interpolation skipped: exact quadratic OT required"
            )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
