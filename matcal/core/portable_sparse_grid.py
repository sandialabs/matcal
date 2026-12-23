"""
PyApprox-independent combination sparse-grid surrogates.

MatCal trains adaptive sparse grids with PyApprox, but pickling PyApprox
objects ties a saved surrogate to the PyApprox class layout of the version that
trained it. This module stores the same interpolant as plain NumPy arrays and
evaluates it with NumPy only, so saved surrogates load and evaluate without
PyApprox and keep working across PyApprox versions.

A combination sparse grid is a weighted sum of tensor-product interpolants
(subspaces). Each subspace interpolates its sample values with one
one-dimensional basis per parameter. One-dimensional bases implement
:class:`InterpolationBasis1D`; :class:`LagrangeBasis1D` covers the global
Lagrange bases (Clenshaw-Curtis, Gauss and Leja nodes). Other bases can be
added by implementing the same protocol.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

_NEGLIGIBLE_COEFFICIENT = 1e-14
_NODE_MATCH_RELATIVE_TOLERANCE = 1e-12
_VERIFICATION_RELATIVE_TOLERANCE = 1e-8
_NUMBER_OF_VERIFICATION_SAMPLES = 8
_VERIFICATION_SEED = 20261223


class PortableSparseGridError(RuntimeError):
    """Raised when a sparse grid cannot be converted to or evaluated as a
    portable sparse grid."""


class InterpolationBasis1D(Protocol):
    """One-dimensional interpolation basis of a portable sparse grid.

    Basis function ``j`` belongs to node ``j``. Implementations must be
    picklable and depend only on NumPy.
    """

    @property
    def nodes(self) -> FloatArray:
        """Interpolation nodes, shape ``(n_nodes,)``."""
        ...

    def values(self, points: FloatArray) -> FloatArray:
        """Evaluate every basis function at ``points``.

        :param points: Evaluation points, shape ``(n_points,)``.
        :return: Basis values, shape ``(n_points, n_nodes)``.
        """
        ...

    def derivatives(self, points: FloatArray, order: int) -> FloatArray:
        """Evaluate the ``order``-th derivative of every basis function.

        :param points: Evaluation points, shape ``(n_points,)``.
        :param order: Derivative order; ``0`` returns :meth:`values`.
        :return: Derivative values, shape ``(n_points, n_nodes)``.
        :raises NotImplementedError: If the basis does not support ``order``.
        """
        ...


class LagrangeBasis1D:
    """Global Lagrange basis on arbitrary distinct nodes, evaluated with the
    barycentric formula."""

    def __init__(self, nodes: ArrayLike) -> None:
        """
        :param nodes: Distinct interpolation nodes in parameter space.
        :raises PortableSparseGridError: If ``nodes`` is empty or has repeats.
        """
        self._nodes: FloatArray = _validated_nodes(nodes)
        self._weights: FloatArray = _barycentric_weights(self._nodes)

    def __repr__(self) -> str:
        return f"LagrangeBasis1D(n_nodes={self._nodes.size})"

    @property
    def nodes(self) -> FloatArray:
        """Interpolation nodes, shape ``(n_nodes,)``."""
        return self._nodes.copy()

    def values(self, points: FloatArray) -> FloatArray:
        """Evaluate every Lagrange basis function at ``points``.

        :param points: Evaluation points, shape ``(n_points,)``.
        :return: Basis values, shape ``(n_points, n_nodes)``.
        """
        points = np.asarray(points, dtype=float).ravel()
        if self._nodes.size == 1:
            return np.ones((points.size, 1))
        differences = points[:, None] - self._nodes[None, :]
        on_node = differences == 0.0
        differences[on_node] = 1.0
        terms = self._weights / differences
        basis = terms / terms.sum(axis=1, keepdims=True)
        rows_on_node = on_node.any(axis=1)
        basis[rows_on_node] = on_node[rows_on_node].astype(float)
        return basis

    def derivatives(self, points: FloatArray, order: int) -> FloatArray:
        """Evaluate the ``order``-th derivative of every basis function.

        Only ``order=0`` is available until surrogate gradients are added.

        :param points: Evaluation points, shape ``(n_points,)``.
        :param order: Derivative order.
        :return: Basis values for ``order=0``, shape ``(n_points, n_nodes)``.
        :raises NotImplementedError: If ``order`` is not ``0``.
        """
        if order == 0:
            return self.values(points)
        raise NotImplementedError(
            f"{type(self).__name__} derivatives of order {order} are not "
            "implemented yet."
        )


class TensorProductSubspace:
    """Tensor-product interpolant of one sparse-grid subspace."""

    def __init__(
        self,
        bases: Sequence[InterpolationBasis1D],
        node_indices: ArrayLike,
        values: ArrayLike,
    ) -> None:
        """
        :param bases: One basis per parameter.
        :param node_indices: For every subspace sample, the index of its node
            in each basis, shape ``(n_parameters, n_samples)``.
        :param values: Sample values, shape ``(n_qois, n_samples)``.
        :raises PortableSparseGridError: If the shapes are inconsistent or an
            index does not name a node of its basis.
        """
        self._bases: tuple[InterpolationBasis1D, ...] = tuple(bases)
        self._node_indices: IntArray = np.asarray(node_indices, dtype=np.int64)
        self._values: FloatArray = np.asarray(values, dtype=float)
        _check_subspace_arrays(self._bases, self._node_indices, self._values)

    def __repr__(self) -> str:
        return (
            f"TensorProductSubspace(n_parameters={self.n_parameters}, "
            f"n_samples={self._values.shape[1]}, n_qois={self.n_qois})"
        )

    @property
    def n_parameters(self) -> int:
        """Number of parameters."""
        return len(self._bases)

    @property
    def n_qois(self) -> int:
        """Number of quantities of interest."""
        return self._values.shape[0]

    def __call__(self, samples: FloatArray) -> FloatArray:
        """Evaluate the interpolant.

        :param samples: Points, shape ``(n_parameters, n_points)``.
        :return: Values, shape ``(n_qois, n_points)``.
        """
        basis_products = np.ones((samples.shape[1], self._values.shape[1]))
        for dimension, basis in enumerate(self._bases):
            basis_values = basis.values(samples[dimension])
            basis_products *= basis_values[:, self._node_indices[dimension]]
        return self._values @ basis_products.T


class PortableSparseGrid:
    """Combination sparse grid: a weighted sum of tensor-product subspaces."""

    def __init__(
        self,
        subspaces: Sequence[TensorProductSubspace],
        coefficients: ArrayLike,
    ) -> None:
        """
        :param subspaces: The tensor-product subspaces.
        :param coefficients: Combination coefficient of each subspace.
        :raises PortableSparseGridError: If there are no subspaces, the number
            of coefficients differs from the number of subspaces, or the
            subspaces disagree on the number of parameters or QoIs.
        """
        self._subspaces: tuple[TensorProductSubspace, ...] = tuple(subspaces)
        self._coefficients: FloatArray = np.asarray(coefficients, dtype=float)
        _check_combination(self._subspaces, self._coefficients)

    def __repr__(self) -> str:
        return (
            f"PortableSparseGrid(n_subspaces={len(self._subspaces)}, "
            f"n_parameters={self.n_parameters}, n_qois={self.n_qois})"
        )

    @property
    def n_parameters(self) -> int:
        """Number of parameters."""
        return self._subspaces[0].n_parameters

    @property
    def n_qois(self) -> int:
        """Number of quantities of interest."""
        return self._subspaces[0].n_qois

    @property
    def subspaces(self) -> tuple[TensorProductSubspace, ...]:
        """The tensor-product subspaces."""
        return self._subspaces

    @property
    def coefficients(self) -> FloatArray:
        """Combination coefficient of each subspace."""
        return self._coefficients.copy()

    def __call__(self, samples: ArrayLike) -> FloatArray:
        """Evaluate the sparse grid.

        :param samples: Points in parameter space, shape
            ``(n_parameters, n_points)``, the PyApprox orientation.
        :return: Values, shape ``(n_qois, n_points)``.
        :raises PortableSparseGridError: If ``samples`` has the wrong shape.
        """
        samples = self._checked_samples(samples)
        result = np.zeros((self.n_qois, samples.shape[1]))
        for subspace, coefficient in zip(self._subspaces, self._coefficients):
            if abs(coefficient) > _NEGLIGIBLE_COEFFICIENT:
                result += coefficient * subspace(samples)
        return result

    def _checked_samples(self, samples: ArrayLike) -> FloatArray:
        samples = np.asarray(samples, dtype=float)
        if samples.ndim != 2 or samples.shape[0] != self.n_parameters:
            raise PortableSparseGridError(
                f"Samples must have shape ({self.n_parameters}, n_points). "
                f"Received {samples.shape}."
            )
        return samples


@dataclass(frozen=True)
class PortableSparseGridFitResult:
    """Portable counterpart of a PyApprox adaptive sparse-grid fit result.

    It has the same attributes, so code that reads ``result.surrogate`` or
    the fit summary works with either.

    :param surrogate: The portable sparse grid.
    :param indices: Subspace multi-indices, shape
        ``(n_parameters, n_subspaces)``.
    :param coefficients: Combination coefficient of each subspace.
    :param nsamples: Number of training samples.
    :param error: Final refinement error indicator.
    :param nsteps: Number of refinement steps.
    :param converged: Whether the refinement met its tolerance.
    """

    surrogate: PortableSparseGrid
    indices: IntArray
    coefficients: FloatArray
    nsamples: int
    error: float
    nsteps: int
    converged: bool


def portable_sparse_grid_from_pyapprox(
    result: Any, bounds: ArrayLike
) -> PortableSparseGridFitResult:
    """Convert a PyApprox adaptive sparse-grid fit result with a global
    Lagrange basis to a :class:`PortableSparseGridFitResult`.

    The conversion uses PyApprox's public accessors only. The converted grid
    is evaluated against the PyApprox grid at fixed points inside ``bounds``,
    so a basis this module cannot reproduce is reported instead of being
    saved with wrong values.

    :param result: A PyApprox ``AdaptiveSparseGridFitResult``.
    :param bounds: Parameter bounds, shape ``(n_parameters, 2)``.
    :return: The portable fit result.
    :raises PortableSparseGridError: If a subspace has no values, a sample is
        not on its subspace's tensor grid, or the converted grid does not
        reproduce the PyApprox grid.
    """
    pyapprox_grid = result.surrogate
    portable_grid = PortableSparseGrid(
        [_subspace_from_pyapprox(subspace) for subspace in pyapprox_grid.subspaces()],
        np.asarray(pyapprox_grid.coefficients(), dtype=float),
    )
    _verify_against_pyapprox(portable_grid, pyapprox_grid, bounds)
    return PortableSparseGridFitResult(
        surrogate=portable_grid,
        indices=np.array(result.indices, dtype=np.int64),
        coefficients=np.array(result.coefficients, dtype=float),
        nsamples=int(result.nsamples),
        error=float(result.error),
        nsteps=int(result.nsteps),
        converged=bool(result.converged),
    )


def _validated_nodes(nodes: ArrayLike) -> FloatArray:
    nodes = np.asarray(nodes, dtype=float).ravel()
    if nodes.size == 0:
        raise PortableSparseGridError("A basis needs at least one node.")
    if np.unique(nodes).size != nodes.size:
        raise PortableSparseGridError(f"Basis nodes must be distinct: {nodes}.")
    return nodes


def _barycentric_weights(nodes: FloatArray) -> FloatArray:
    # Weights are computed on nodes mapped to [-1, 1] and normalized: a common
    # factor cancels in the barycentric formula, and wide parameter ranges
    # would otherwise overflow the products.
    if nodes.size == 1:
        return np.ones(1)
    center, half_width = (nodes.max() + nodes.min()) / 2, np.ptp(nodes) / 2
    scaled = (nodes - center) / half_width
    differences = scaled[:, None] - scaled[None, :]
    np.fill_diagonal(differences, 1.0)
    weights = 1.0 / differences.prod(axis=1)
    return weights / np.abs(weights).max()


def _check_subspace_arrays(
    bases: tuple[InterpolationBasis1D, ...],
    node_indices: IntArray,
    values: FloatArray,
) -> None:
    n_samples = values.shape[1] if values.ndim == 2 else -1
    if node_indices.shape != (len(bases), n_samples):
        raise PortableSparseGridError(
            f"node_indices must have shape ({len(bases)}, n_samples) and values "
            f"(n_qois, n_samples). Received {node_indices.shape} and "
            f"{values.shape}."
        )
    n_nodes = np.array([basis.nodes.size for basis in bases])[:, None]
    if np.any(node_indices < 0) or np.any(node_indices >= n_nodes):
        raise PortableSparseGridError("node_indices refer to nodes that do not exist.")


def _check_combination(
    subspaces: tuple[TensorProductSubspace, ...], coefficients: FloatArray
) -> None:
    if not subspaces or coefficients.shape != (len(subspaces),):
        raise PortableSparseGridError(
            f"Need one coefficient per subspace and at least one subspace. "
            f"Received {len(subspaces)} subspaces and coefficients of shape "
            f"{coefficients.shape}."
        )
    shapes = {(subspace.n_parameters, subspace.n_qois) for subspace in subspaces}
    if len(shapes) != 1:
        raise PortableSparseGridError(
            f"Subspaces disagree on (n_parameters, n_qois): {sorted(shapes)}."
        )


def _subspace_from_pyapprox(subspace: Any) -> TensorProductSubspace:
    values = subspace.get_values()
    if values is None:
        raise PortableSparseGridError(
            f"Sparse-grid subspace {np.asarray(subspace.get_index())} has no "
            "values; only fitted sparse grids can be converted."
        )
    samples = np.asarray(subspace.get_samples(), dtype=float)
    nodes_1d = [
        np.asarray(subspace.get_samples_1d(dimension), dtype=float).ravel()
        for dimension in range(samples.shape[0])
    ]
    node_indices = np.array(
        [_match_nodes(samples[dim], nodes) for dim, nodes in enumerate(nodes_1d)]
    )
    bases = [LagrangeBasis1D(nodes) for nodes in nodes_1d]
    return TensorProductSubspace(bases, node_indices, np.asarray(values, dtype=float))


def _match_nodes(coordinates: FloatArray, nodes: FloatArray) -> IntArray:
    indices = np.abs(coordinates[:, None] - nodes[None, :]).argmin(axis=1)
    tolerance = _NODE_MATCH_RELATIVE_TOLERANCE * max(np.abs(nodes).max(), 1.0)
    if np.any(np.abs(nodes[indices] - coordinates) > tolerance):
        raise PortableSparseGridError(
            "Sparse-grid samples are not on their subspace's tensor grid."
        )
    return indices


def _verify_against_pyapprox(
    portable_grid: PortableSparseGrid, pyapprox_grid: Any, bounds: ArrayLike
) -> None:
    samples = _verification_samples(np.asarray(bounds, dtype=float))
    expected = np.asarray(pyapprox_grid(samples), dtype=float)
    difference = np.abs(portable_grid(samples) - expected).max()
    scale = max(np.abs(expected).max(), np.finfo(float).tiny)
    if difference > _VERIFICATION_RELATIVE_TOLERANCE * scale:
        raise PortableSparseGridError(
            "The portable sparse grid does not reproduce the PyApprox sparse "
            f"grid (max difference {difference:.3e}, max value {scale:.3e}); "
            "its basis is probably not a global Lagrange basis."
        )


def _verification_samples(bounds: FloatArray) -> FloatArray:
    unit_samples = np.random.default_rng(_VERIFICATION_SEED).random(
        (bounds.shape[0], _NUMBER_OF_VERIFICATION_SAMPLES)
    )
    return bounds[:, :1] + unit_samples * (bounds[:, 1:] - bounds[:, :1])
