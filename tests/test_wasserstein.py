"""Tests for agent-wasserstein-geometry."""

import numpy as np
import pytest

from agent_wasserstein_geometry import (
    AgentTransportAnalyzer,
    BarycenterResult,
    TransportPlan,
)


class TestTransportPlan:
    """Test TransportPlan dataclass."""

    def test_summary(self):
        plan = np.array([[0.5, 0.0], [0.0, 0.5]])
        tp = TransportPlan(
            plan=plan,
            cost=10.0,
            distance=3.16,
            n_source=2,
            n_target=2,
        )
        summary = tp.summary()
        assert "Transport Plan" in summary
        assert "3.16" in summary
        assert "source[0]" in summary

    def test_summary_empty_plan(self):
        plan = np.zeros((2, 2))
        tp = TransportPlan(
            plan=plan,
            cost=0.0,
            distance=0.0,
            n_source=2,
            n_target=2,
        )
        summary = tp.summary()
        assert "Non-zero transports: 0" in summary


class TestAgentTransportAnalyzer:
    """Test AgentTransportAnalyzer class."""

    def test_init_default(self):
        analyzer = AgentTransportAnalyzer()
        assert analyzer.metric == "sqeuclidean"
        assert analyzer.reg is None
        assert analyzer.num_iter_max == 1000

    def test_init_custom(self):
        analyzer = AgentTransportAnalyzer(
            metric="cosine",
            reg=0.1,
            num_iter_max=500,
        )
        assert analyzer.metric == "cosine"
        assert analyzer.reg == 0.1
        assert analyzer.num_iter_max == 500

    def test_init_invalid_metric(self):
        with pytest.raises(ValueError, match="Unknown metric"):
            AgentTransportAnalyzer(metric="invalid")

    def test_init_invalid_reg(self):
        with pytest.raises(ValueError, match="reg must be positive"):
            AgentTransportAnalyzer(reg=-0.1)


class TestWassersteinDistance:
    """Test wasserstein_distance method."""

    def test_identical_states(self):
        analyzer = AgentTransportAnalyzer()
        state = np.random.randn(10, 5)
        distance = analyzer.wasserstein_distance(state, state)
        assert distance == pytest.approx(0.0, abs=1e-6)

    def test_different_states(self):
        analyzer = AgentTransportAnalyzer()
        state_a = np.zeros((10, 5))
        state_b = np.ones((10, 5))
        distance = analyzer.wasserstein_distance(state_a, state_b)
        assert distance > 0

    def test_with_weights(self):
        analyzer = AgentTransportAnalyzer()
        state_a = np.random.randn(10, 5)
        state_b = np.random.randn(10, 5)
        weights_a = np.ones(10) / 10
        weights_b = np.ones(10) / 10
        distance = analyzer.wasserstein_distance(state_a, state_b, weights_a, weights_b)
        assert distance >= 0

    def test_1d_states(self):
        analyzer = AgentTransportAnalyzer()
        state_a = np.array([1.0, 2.0, 3.0])
        state_b = np.array([4.0, 5.0, 6.0])
        distance = analyzer.wasserstein_distance(state_a, state_b)
        assert distance > 0

    def test_empty_state_raises(self):
        analyzer = AgentTransportAnalyzer()
        with pytest.raises(ValueError, match="state cannot be empty"):
            analyzer.wasserstein_distance(np.array([]), np.array([1.0]))

    def test_nan_state_raises(self):
        analyzer = AgentTransportAnalyzer()
        state_a = np.array([[1.0, np.nan]])
        state_b = np.array([[2.0, 3.0]])
        with pytest.raises(ValueError, match="non-finite"):
            analyzer.wasserstein_distance(state_a, state_b)

    def test_invalid_weights_length(self):
        analyzer = AgentTransportAnalyzer()
        state_a = np.random.randn(10, 5)
        state_b = np.random.randn(10, 5)
        weights_a = np.ones(5) / 5  # Wrong length
        with pytest.raises(ValueError, match="weights length"):
            analyzer.wasserstein_distance(state_a, state_b, weights_a)

    def test_negative_weights_raises(self):
        analyzer = AgentTransportAnalyzer()
        state_a = np.random.randn(10, 5)
        state_b = np.random.randn(10, 5)
        weights_a = -np.ones(10) / 10
        with pytest.raises(ValueError, match="non-negative"):
            analyzer.wasserstein_distance(state_a, state_b, weights_a)


class TestTransportPlanMethod:
    """Test transport_plan method."""

    def test_returns_transport_plan(self):
        analyzer = AgentTransportAnalyzer()
        state_a = np.random.randn(10, 5)
        state_b = np.random.randn(10, 5)
        plan = analyzer.transport_plan(state_a, state_b)
        assert isinstance(plan, TransportPlan)
        assert plan.plan.shape == (10, 10)
        assert plan.cost >= 0
        assert plan.distance >= 0

    def test_plan_sums_to_one(self):
        analyzer = AgentTransportAnalyzer()
        state_a = np.random.randn(10, 5)
        state_b = np.random.randn(10, 5)
        plan = analyzer.transport_plan(state_a, state_b)
        assert plan.plan.sum() == pytest.approx(1.0, abs=1e-6)

    def test_plan_marginals(self):
        analyzer = AgentTransportAnalyzer()
        state_a = np.random.randn(10, 5)
        state_b = np.random.randn(10, 5)
        plan = analyzer.transport_plan(state_a, state_b)
        # Marginals should match uniform weights
        assert plan.plan.sum(axis=1) == pytest.approx(np.ones(10) / 10, abs=1e-6)
        assert plan.plan.sum(axis=0) == pytest.approx(np.ones(10) / 10, abs=1e-6)


class TestBarycenter:
    """Test barycenter method."""

    def test_two_states(self):
        analyzer = AgentTransportAnalyzer()
        state_a = np.random.randn(10, 5)
        state_b = np.random.randn(10, 5)
        result = analyzer.barycenter([state_a, state_b])
        assert isinstance(result, BarycenterResult)
        assert result.n_states == 2
        assert len(result.distances) == 2
        assert all(d >= 0 for d in result.distances)

    def test_three_states(self):
        analyzer = AgentTransportAnalyzer()
        states = [np.random.randn(10, 5) for _ in range(3)]
        result = analyzer.barycenter(states)
        assert result.n_states == 3

    def test_single_state_raises(self):
        analyzer = AgentTransportAnalyzer()
        with pytest.raises(ValueError, match="Need at least 2 states"):
            analyzer.barycenter([np.random.randn(10, 5)])

    def test_dimension_mismatch_raises(self):
        analyzer = AgentTransportAnalyzer()
        state_a = np.random.randn(10, 5)
        state_b = np.random.randn(10, 7)
        with pytest.raises(ValueError, match="dimension"):
            analyzer.barycenter([state_a, state_b])


class TestGeodesic:
    """Test geodesic method."""

    def test_returns_path(self):
        analyzer = AgentTransportAnalyzer()
        state_a = np.random.randn(10, 5)
        state_b = np.random.randn(10, 5)
        path = analyzer.geodesic(state_a, state_b, n_steps=5)
        assert len(path) == 7  # 5 intermediate + 2 endpoints
        assert path[0].shape == state_a.shape
        assert path[-1].shape == state_b.shape

    def test_endpoints_match(self):
        analyzer = AgentTransportAnalyzer()
        state_a = np.random.randn(10, 5)
        state_b = np.random.randn(10, 5)
        path = analyzer.geodesic(state_a, state_b, n_steps=3)
        np.testing.assert_array_equal(path[0], state_a)
        np.testing.assert_array_equal(path[-1], state_b)


class TestDisplacementInterpolation:
    """Test displacement_interpolation method."""

    def test_t_zero(self):
        analyzer = AgentTransportAnalyzer()
        state_a = np.random.randn(10, 5)
        state_b = np.random.randn(10, 5)
        result = analyzer.displacement_interpolation(state_a, state_b, t=0.0)
        np.testing.assert_array_equal(result, state_a)

    def test_t_one(self):
        analyzer = AgentTransportAnalyzer()
        state_a = np.random.randn(10, 5)
        state_b = np.random.randn(10, 5)
        result = analyzer.displacement_interpolation(state_a, state_b, t=1.0)
        np.testing.assert_array_equal(result, state_b)

    def test_t_half(self):
        analyzer = AgentTransportAnalyzer()
        state_a = np.zeros((10, 5))
        state_b = np.ones((10, 5))
        result = analyzer.displacement_interpolation(state_a, state_b, t=0.5)
        expected = 0.5 * state_a + 0.5 * state_b
        np.testing.assert_array_almost_equal(result, expected)

    def test_invalid_t_raises(self):
        analyzer = AgentTransportAnalyzer()
        state_a = np.random.randn(10, 5)
        state_b = np.random.randn(10, 5)
        with pytest.raises(ValueError, match="t must be in"):
            analyzer.displacement_interpolation(state_a, state_b, t=-0.1)
        with pytest.raises(ValueError, match="t must be in"):
            analyzer.displacement_interpolation(state_a, state_b, t=1.1)


class TestValidation:
    """Test input validation."""

    def test_validate_state_1d(self):
        analyzer = AgentTransportAnalyzer()
        state = np.array([1.0, 2.0, 3.0])
        validated = analyzer._validate_state(state)
        assert validated.shape == (3, 1)

    def test_validate_state_2d(self):
        analyzer = AgentTransportAnalyzer()
        state = np.random.randn(10, 5)
        validated = analyzer._validate_state(state)
        assert validated.shape == (10, 5)

    def test_validate_state_3d_raises(self):
        analyzer = AgentTransportAnalyzer()
        state = np.random.randn(10, 5, 3)
        with pytest.raises(ValueError, match="1D or 2D"):
            analyzer._validate_state(state)

    def test_validate_weights_normalizes(self):
        analyzer = AgentTransportAnalyzer()
        weights = np.array([2.0, 2.0, 2.0])
        validated = analyzer._validate_weights(weights, 3)
        assert validated.sum() == pytest.approx(1.0)

    def test_validate_weights_zero_sum_raises(self):
        analyzer = AgentTransportAnalyzer()
        weights = np.zeros(3)
        with pytest.raises(ValueError, match="positive"):
            analyzer._validate_weights(weights, 3)


class TestMetrics:
    """Test different distance metrics."""

    def test_euclidean(self):
        analyzer = AgentTransportAnalyzer(metric="euclidean")
        state_a = np.random.randn(10, 5)
        state_b = np.random.randn(10, 5)
        distance = analyzer.wasserstein_distance(state_a, state_b)
        assert distance >= 0

    def test_cosine(self):
        analyzer = AgentTransportAnalyzer(metric="cosine")
        state_a = np.random.randn(10, 5)
        state_b = np.random.randn(10, 5)
        distance = analyzer.wasserstein_distance(state_a, state_b)
        assert distance >= 0

    def test_cityblock(self):
        analyzer = AgentTransportAnalyzer(metric="cityblock")
        state_a = np.random.randn(10, 5)
        state_b = np.random.randn(10, 5)
        distance = analyzer.wasserstein_distance(state_a, state_b)
        assert distance >= 0


class TestRegularization:
    """Test entropy regularization."""

    def test_sinkhorn(self):
        analyzer = AgentTransportAnalyzer(reg=0.1)
        state_a = np.random.randn(10, 5)
        state_b = np.random.randn(10, 5)
        distance = analyzer.wasserstein_distance(state_a, state_b)
        assert distance >= 0

    def test_sinkhorn_plan(self):
        analyzer = AgentTransportAnalyzer(reg=0.1)
        state_a = np.random.randn(10, 5)
        state_b = np.random.randn(10, 5)
        plan = analyzer.transport_plan(state_a, state_b)
        assert plan.plan.shape == (10, 10)
        assert plan.plan.sum() == pytest.approx(1.0, abs=1e-6)
