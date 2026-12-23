import pickle
import unittest

import numpy as np

from matcal.core.adaptive_surrogates import _setup_pyapprox_adaptive_sparse_grid_fitter
from matcal.core.portable_sparse_grid import (
    LagrangeBasis1D,
    PortableSparseGrid,
    PortableSparseGridError,
    PortableSparseGridFitResult,
    TensorProductSubspace,
    portable_sparse_grid_from_pyapprox,
)
from matcal.core.tests.MatcalUnitTest import MatcalUnitTest

try:
    import pyapprox  # noqa: F401

    HAS_PYAPPROX = True
except ImportError:
    HAS_PYAPPROX = False


def clenshaw_curtis_nodes(n_nodes: int, lower: float, upper: float) -> np.ndarray:
    unit = (1 - np.cos(np.pi * np.arange(n_nodes) / max(n_nodes - 1, 1))) / 2
    return lower + (upper - lower) * unit


def tensor_subspace(nodes_1d, function) -> TensorProductSubspace:
    grids = np.meshgrid(*nodes_1d, indexing="ij")
    node_indices = np.array(
        [index.ravel() for index in np.indices([len(n) for n in nodes_1d])]
    )
    values = np.atleast_2d(function(*[grid.ravel() for grid in grids]))
    return TensorProductSubspace(
        [LagrangeBasis1D(nodes) for nodes in nodes_1d], node_indices, values
    )


def smooth_response(samples: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    unit = (samples - bounds[:, :1]) / (bounds[:, 1:] - bounds[:, :1])
    time = np.linspace(0.0, 1.0, 5)[:, None]
    return np.exp(-unit[0] * time) * np.cos(2 * unit[1] + time) + 10 * unit[1]


def fit_sparse_grid(bounds: np.ndarray, basis_type: str, n_steps: int = 8):
    fitter = _setup_pyapprox_adaptive_sparse_grid_fitter(
        bounds.shape[0], bounds, basis_type=basis_type, max_level=6
    )
    for _ in range(n_steps):
        samples = fitter.step_samples()
        if samples is None:
            break
        fitter.step_values(smooth_response(samples, bounds))
    return fitter.result()


class _FakePyapproxSubspace:
    def __init__(self, samples_1d, samples, values):
        self._samples_1d = samples_1d
        self._samples = samples
        self._values = values

    def get_index(self):
        return np.zeros(len(self._samples_1d), dtype=int)

    def get_samples(self):
        return self._samples

    def get_samples_1d(self, dimension):
        return self._samples_1d[dimension][None, :]

    def get_values(self):
        return self._values


class _FakePyapproxGrid:
    def __init__(self, subspaces):
        self._subspaces = subspaces

    def subspaces(self):
        return list(self._subspaces)

    def coefficients(self):
        return np.ones(len(self._subspaces))


class _FakePyapproxResult:
    def __init__(self, subspaces):
        self.surrogate = _FakePyapproxGrid(subspaces)


class TestLagrangeBasis1D(MatcalUnitTest):
    def setUp(self):
        super().setUp(__file__)

    def test_values_are_identity_at_nodes(self):
        nodes = clenshaw_curtis_nodes(9, 60.0, 80.0)
        np.testing.assert_allclose(LagrangeBasis1D(nodes).values(nodes), np.eye(9))

    def test_reproduces_polynomial_on_wide_range(self):
        nodes = clenshaw_curtis_nodes(33, 0.0, 5000.0)
        polynomial = np.polynomial.Polynomial(
            np.random.default_rng(0).normal(size=33), domain=[0.0, 5000.0]
        )
        points = np.random.default_rng(1).uniform(0.0, 5000.0, 50)
        interpolated = LagrangeBasis1D(nodes).values(points) @ polynomial(nodes)
        scale = np.abs(polynomial(points)).max()
        np.testing.assert_allclose(interpolated, polynomial(points), atol=1e-10 * scale)

    def test_single_node_is_constant(self):
        values = LagrangeBasis1D([3.0]).values(np.array([-1.0, 3.0, 7.0]))
        np.testing.assert_array_equal(values, np.ones((3, 1)))

    def test_rejects_empty_or_repeated_nodes(self):
        with self.assertRaises(PortableSparseGridError):
            LagrangeBasis1D([])
        with self.assertRaises(PortableSparseGridError):
            LagrangeBasis1D([0.0, 1.0, 1.0])

    def test_derivative_order_zero_is_values(self):
        basis = LagrangeBasis1D(clenshaw_curtis_nodes(5, -1.0, 1.0))
        points = np.array([-0.3, 0.2, 0.9])
        np.testing.assert_array_equal(
            basis.derivatives(points, 0), basis.values(points)
        )

    def test_gradients_are_not_implemented_yet(self):
        basis = LagrangeBasis1D(clenshaw_curtis_nodes(5, -1.0, 1.0))
        with self.assertRaises(NotImplementedError):
            basis.derivatives(np.array([0.1]), 1)

    def test_nodes_are_a_copy_and_repr_names_size(self):
        basis = LagrangeBasis1D([0.0, 1.0])
        basis.nodes[0] = 5.0
        np.testing.assert_array_equal(basis.nodes, [0.0, 1.0])
        self.assertEqual(repr(basis), "LagrangeBasis1D(n_nodes=2)")


class TestTensorProductSubspace(MatcalUnitTest):
    def setUp(self):
        super().setUp(__file__)

    def test_interpolates_tensor_polynomial_exactly(self):
        nodes_1d = [
            clenshaw_curtis_nodes(5, 0.0, 2.0),
            clenshaw_curtis_nodes(3, -1.0, 1.0),
        ]
        subspace = tensor_subspace(nodes_1d, lambda x, y: x**4 * y**2 - 3 * x * y + 1)
        rng = np.random.default_rng(2)
        points = rng.uniform([[0.0], [-1.0]], [[2.0], [1.0]], (2, 20))
        expected = points[0] ** 4 * points[1] ** 2 - 3 * points[0] * points[1] + 1
        np.testing.assert_allclose(
            subspace(points)[0], expected, rtol=1e-12, atol=1e-12
        )
        self.assertEqual((subspace.n_parameters, subspace.n_qois), (2, 1))
        self.assertIn("n_samples=15", repr(subspace))

    def test_rejects_inconsistent_shapes(self):
        bases = [LagrangeBasis1D([0.0, 1.0])]
        with self.assertRaises(PortableSparseGridError):
            TensorProductSubspace(bases, [[0, 1]], np.ones((1, 3)))

    def test_rejects_indices_of_missing_nodes(self):
        bases = [LagrangeBasis1D([0.0, 1.0])]
        with self.assertRaises(PortableSparseGridError):
            TensorProductSubspace(bases, [[0, 2]], np.ones((1, 2)))


class TestPortableSparseGrid(MatcalUnitTest):
    def setUp(self):
        super().setUp(__file__)
        nodes = clenshaw_curtis_nodes(3, 0.0, 1.0)
        self.coarse = tensor_subspace([nodes[[1]]], lambda x: np.vstack([x, 2 * x]))
        self.fine = tensor_subspace([nodes], lambda x: np.vstack([x**2, x]))

    def test_evaluates_weighted_sum_of_subspaces(self):
        grid = PortableSparseGrid([self.coarse, self.fine], [-1.0, 2.0])
        points = np.array([[0.1, 0.7]])
        expected = 2.0 * self.fine(points) - self.coarse(points)
        np.testing.assert_allclose(grid(points), expected)
        self.assertEqual((grid.n_parameters, grid.n_qois), (1, 2))
        np.testing.assert_array_equal(grid.coefficients, [-1.0, 2.0])
        self.assertEqual(len(grid.subspaces), 2)
        self.assertIn("n_subspaces=2", repr(grid))

    def test_skips_negligible_coefficients(self):
        grid = PortableSparseGrid([self.coarse, self.fine], [1e-16, 1.0])
        points = np.array([[0.3]])
        np.testing.assert_array_equal(grid(points), self.fine(points))

    def test_rejects_wrongly_oriented_samples(self):
        grid = PortableSparseGrid([self.fine], [1.0])
        with self.assertRaises(PortableSparseGridError):
            grid(np.zeros((3, 2)))

    def test_rejects_invalid_combinations(self):
        with self.assertRaises(PortableSparseGridError):
            PortableSparseGrid([], [])
        with self.assertRaises(PortableSparseGridError):
            PortableSparseGrid([self.fine], [1.0, 2.0])
        other = tensor_subspace([np.array([0.0, 1.0])], lambda x: x)
        with self.assertRaises(PortableSparseGridError):
            PortableSparseGrid([self.fine, other], [1.0, 1.0])


class TestPortableSparseGridFromPyapproxErrors(MatcalUnitTest):
    def setUp(self):
        super().setUp(__file__)
        self.bounds = np.array([[0.0, 1.0]])

    def test_rejects_subspace_without_values(self):
        subspace = _FakePyapproxSubspace([np.array([0.5])], np.array([[0.5]]), None)
        with self.assertRaises(PortableSparseGridError):
            portable_sparse_grid_from_pyapprox(
                _FakePyapproxResult([subspace]), self.bounds
            )

    def test_rejects_samples_off_the_tensor_grid(self):
        subspace = _FakePyapproxSubspace(
            [np.array([0.0, 1.0])], np.array([[0.0, 0.4]]), np.ones((1, 2))
        )
        with self.assertRaises(PortableSparseGridError):
            portable_sparse_grid_from_pyapprox(
                _FakePyapproxResult([subspace]), self.bounds
            )


@unittest.skipIf(not HAS_PYAPPROX, "pyapprox not installed")
class TestPortableSparseGridFromPyapprox(MatcalUnitTest):
    def setUp(self):
        super().setUp(__file__)
        self.bounds = np.array([[60.0, 80.0], [0.0, 5000.0]])

    def test_reproduces_lagrange_sparse_grid(self):
        result = fit_sparse_grid(self.bounds, "lagrange")
        portable = portable_sparse_grid_from_pyapprox(result, self.bounds)
        rng = np.random.default_rng(3)
        widths = np.ptp(self.bounds, axis=1)[:, None]
        points = self.bounds[:, :1] + rng.random((2, 40)) * widths
        expected = np.asarray(result.surrogate(points))
        np.testing.assert_allclose(
            portable.surrogate(points), expected, atol=1e-12 * np.abs(expected).max()
        )

    def test_copies_fit_summary(self):
        result = fit_sparse_grid(self.bounds, "lagrange")
        portable = portable_sparse_grid_from_pyapprox(result, self.bounds)
        self.assertIsInstance(portable, PortableSparseGridFitResult)
        np.testing.assert_array_equal(portable.indices, np.asarray(result.indices))
        np.testing.assert_array_equal(
            portable.coefficients, np.asarray(result.coefficients)
        )
        self.assertEqual(
            (portable.nsamples, portable.nsteps, portable.converged, portable.error),
            (result.nsamples, result.nsteps, result.converged, result.error),
        )

    def test_pickle_has_no_pyapprox_objects(self):
        portable = portable_sparse_grid_from_pyapprox(
            fit_sparse_grid(self.bounds, "lagrange"), self.bounds
        )
        self.assertNotIn(b"pyapprox", pickle.dumps(portable))

    def test_rejects_piecewise_basis(self):
        result = fit_sparse_grid(self.bounds, "piecewise")
        with self.assertRaises(PortableSparseGridError):
            portable_sparse_grid_from_pyapprox(result, self.bounds)


if __name__ == "__main__":
    unittest.main()
