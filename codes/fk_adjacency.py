"""Vertex geometry and exact active-piece screening for fractional knapsack.

For ``X = {x in [0, 1]^d : prices.T @ x <= budget}``, this module implements the
strict vertex representation used by the paper's *Polyhedral Decomposition*
(``thm:decomposition``): a vertex is either binary with slack budget, or
budget-tight with exactly one fractional coordinate. It then constructs the
one-skeleton adjacency graph and searches the predicted near-optimal vertices

``A_eta = {v : predicted_cost.T @ (v - v_hat) <= eta / 2}``.

The search realizes *Exact active-piece screening* (``thm:screening``). Its
completeness follows from *Connectivity of predicted near-optimal vertices*
(``prop:active_connectivity``): starting from the nominal minimizer ``v_hat``,
every active vertex can be reached without leaving the active sublevel set.
Canonical rounded keys and gap-first priority queues make the traversal
repeatable across runs. The strict nondegeneracy checks are intentional; they
prevent ambiguous adjacency when a binary point is exactly budget-tight.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
from numbers import Integral
from typing import Callable, Literal

import numpy as np

from .config import VERTEX_TOL


VertexKey = tuple[float, ...]


def _key(vertex: np.ndarray) -> VertexKey:
    return tuple(np.round(vertex, 10))


def _readonly(array: np.ndarray) -> np.ndarray:
    result = np.asarray(array, dtype=float).copy()
    result.setflags(write=False)
    return result


def _load_tolerance(prices: np.ndarray, budget: float) -> float:
    """Bound aggregate load movement caused by endpoint snapping."""
    return VERTEX_TOL * max(1.0, abs(float(budget)), float(np.sum(np.abs(prices))))


def _snap_boundaries(vertex: np.ndarray) -> np.ndarray:
    snapped = np.asarray(vertex, dtype=float).copy()
    snapped[np.abs(snapped) <= VERTEX_TOL] = 0.0
    snapped[np.abs(snapped - 1.0) <= VERTEX_TOL] = 1.0
    return snapped


@dataclass(frozen=True)
class VertexClassification:
    """Structural classification of one validated strict vertex.

    ``kind`` is ``"binary_slack"`` when every coordinate is at an endpoint and
    the budget has strict slack. It is ``"fractional_tight"`` when exactly one
    coordinate is interior and the budget is tight; in that case
    ``fractional_index`` identifies the interior coordinate.
    """

    kind: Literal["binary_slack", "fractional_tight"]
    fractional_index: int | None = None


@dataclass(frozen=True)
class ActiveSearchResult:
    """Immutable evidence from one active-vertex graph traversal.

    ``vertices`` and ``canonical_keys`` contain accepted active vertices in
    nondecreasing predicted-gap order, with canonical key as the deterministic
    tie-break. ``evaluated_gaps`` records every unique vertex whose gap was
    computed, including inactive boundary neighbors encountered while proving
    the search frontier exhausted. It is stored in canonical-key order for
    reproducible serialization. ``truncated`` is true only when an explicit
    active-piece cap stopped a nonempty search frontier; such a result is a
    retained prefix rather than an exact enumeration of ``A_eta``.
    """

    vertices: tuple[np.ndarray, ...]
    canonical_keys: tuple[VertexKey, ...]
    evaluated_gaps: tuple[tuple[VertexKey, float], ...]
    truncated: bool = False

    def __post_init__(self) -> None:
        vertices = tuple(_readonly(vertex) for vertex in self.vertices)
        if len(vertices) != len(self.canonical_keys):
            raise ValueError("vertices and canonical_keys must have matching lengths")
        if tuple(_key(vertex) for vertex in vertices) != self.canonical_keys:
            raise ValueError("canonical_keys must match vertices")
        evaluated_keys = tuple(key for key, _ in self.evaluated_gaps)
        if len(evaluated_keys) != len(set(evaluated_keys)) or evaluated_keys != tuple(sorted(evaluated_keys)):
            raise ValueError("evaluated_gaps must be unique and canonical-key ordered")
        if not all(np.isfinite(gap) and gap >= 0.0 for _, gap in self.evaluated_gaps):
            raise ValueError("evaluated gaps must be finite and nonnegative")
        object.__setattr__(self, "vertices", vertices)

    @property
    def active_count(self) -> int:
        return len(self.vertices)


def _validate_vertex_inputs(x: np.ndarray, prices: np.ndarray, budget: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    vertex = np.asarray(x, dtype=float)
    price_vector = np.asarray(prices, dtype=float)
    if vertex.ndim != 1 or price_vector.ndim != 1 or vertex.shape != price_vector.shape or vertex.size == 0:
        raise ValueError("vertex and prices must be matching nonempty vectors")
    if not np.all(np.isfinite(vertex)) or not np.all(np.isfinite(price_vector)) or not np.isfinite(budget):
        raise ValueError("vertex, prices, and budget must be finite")
    if np.any(price_vector <= 0.0) or budget < 0.0:
        raise ValueError("prices must be positive and budget nonnegative")
    if np.any(vertex < -VERTEX_TOL) or np.any(vertex > 1.0 + VERTEX_TOL):
        raise ValueError("vertex violates bounds")
    budget_value = float(budget)
    load_tolerance = _load_tolerance(price_vector, budget_value)
    vertex = _snap_boundaries(vertex)
    if float(price_vector @ vertex) > budget_value + load_tolerance:
        raise ValueError("vertex must satisfy budget feasibility")
    return vertex, price_vector.copy(), budget_value, load_tolerance


def _normalise_and_classify(x: np.ndarray, prices: np.ndarray, budget: float) -> tuple[np.ndarray, np.ndarray, float, VertexClassification]:
    vertex, price_vector, budget_value, load_tolerance = _validate_vertex_inputs(x, prices, budget)
    load = float(price_vector @ vertex)
    fractional_indices = np.flatnonzero((vertex > VERTEX_TOL) & (vertex < 1.0 - VERTEX_TOL))
    if fractional_indices.size == 0:
        if abs(load - budget_value) <= load_tolerance:
            raise ValueError("budget-tight binary degeneracy prevents strict vertex classification")
        if load >= budget_value - load_tolerance:
            raise ValueError("binary vertex must have slack budget")
        return vertex, price_vector, budget_value, VertexClassification("binary_slack")
    if fractional_indices.size > 1:
        raise ValueError("vertex has multiple fractional coordinates")
    if abs(load - budget_value) > load_tolerance:
        raise ValueError("fractional vertex must be budget-tight")
    fractional_index = int(fractional_indices[0])
    other_load = float(price_vector @ vertex - price_vector[fractional_index] * vertex[fractional_index])
    vertex[fractional_index] = (budget_value - other_load) / price_vector[fractional_index]
    if vertex[fractional_index] < -VERTEX_TOL or vertex[fractional_index] > 1.0 + VERTEX_TOL:
        raise ValueError("projected fractional coordinate violates bounds")
    vertex = _snap_boundaries(vertex)
    load = float(price_vector @ vertex)
    fractional_indices = np.flatnonzero((vertex > VERTEX_TOL) & (vertex < 1.0 - VERTEX_TOL))
    if fractional_indices.size == 0:
        if abs(load - budget_value) <= load_tolerance:
            raise ValueError("budget-tight binary degeneracy prevents strict vertex classification")
        raise ValueError("projected vertex lost its fractional coordinate")
    if fractional_indices.size != 1 or abs(load - budget_value) > load_tolerance:
        raise ValueError("projected fractional vertex is not strict and budget-tight")
    return vertex, price_vector, budget_value, VertexClassification("fractional_tight", int(fractional_indices[0]))


def classify_vertex(x: np.ndarray, prices: np.ndarray, budget: float) -> VertexClassification:
    """Validate and classify a strict fractional-knapsack vertex.

    Coordinates within ``VERTEX_TOL`` of zero or one are snapped before the
    structural checks. Fractional points are projected back onto the budget
    hyperplane through their unique interior coordinate. The function rejects
    general feasible points and budget-tight binary degeneracies.
    """
    return _normalise_and_classify(x, prices, budget)[3]


def canonicalize_vertex(x: np.ndarray, prices: np.ndarray, budget: float) -> np.ndarray:
    """Return the read-only canonical representation of a strict vertex.

    Canonicalization applies the same endpoint snapping and budget projection as
    :func:`classify_vertex`; callers can therefore use the rounded canonical key
    as a stable identity across solver calls.
    """
    vertex, _, _, _ = _normalise_and_classify(x, prices, budget)
    return _readonly(vertex)


def _accepted_neighbor(candidate: np.ndarray, prices: np.ndarray, budget: float) -> np.ndarray:
    vertex, _, _, _ = _normalise_and_classify(candidate, prices, budget)
    return _readonly(vertex)


def adjacent_vertices(vertex: np.ndarray, prices: np.ndarray, budget: float) -> list[np.ndarray]:
    """Enumerate one-skeleton neighbors in deterministic canonical-key order.

    At a slack binary vertex, each edge either removes one selected item or adds
    one item until its upper bound or the budget boundary is reached. At a tight
    fractional vertex, one neighbor drops the fractional item and every other
    edge transfers budget between that item and one endpoint coordinate until a
    bound is hit. Candidates are revalidated and canonicalized before
    deduplication.

    Returns
    -------
    list[numpy.ndarray]
        Read-only strict adjacent vertices sorted by their rounded keys.
    """
    current, price_vector, budget_value, classification = _normalise_and_classify(vertex, prices, budget)
    candidates: dict[VertexKey, np.ndarray] = {}

    if classification.kind == "binary_slack":
        # Each incident edge changes one endpoint coordinate: selected items can
        # be removed, while unselected items are increased until either one or
        # the budget hyperplane is reached.
        remaining = budget_value - float(price_vector @ current)
        for index in range(current.size):
            candidate = current.copy()
            if current[index] == 1.0:
                candidate[index] = 0.0
            else:
                candidate[index] = min(1.0, remaining / price_vector[index])
            accepted = _accepted_neighbor(candidate, price_vector, budget_value)
            candidates[_key(accepted)] = accepted
    else:
        fractional_index = classification.fractional_index
        assert fractional_index is not None
        # Dropping the unique fractional coordinate reaches the incident slack
        # binary vertex. Every other edge preserves tight budget while moving
        # that fractional coordinate and one endpoint coordinate toward a bound.
        candidate = current.copy()
        candidate[fractional_index] = 0.0
        accepted = _accepted_neighbor(candidate, price_vector, budget_value)
        candidates[_key(accepted)] = accepted

        for index in range(current.size):
            if index == fractional_index:
                continue
            candidate = current.copy()
            if current[index] == 0.0:
                transfer = min(1.0, price_vector[fractional_index] * current[fractional_index] / price_vector[index])
                candidate[index] += transfer
                candidate[fractional_index] -= price_vector[index] * transfer / price_vector[fractional_index]
            else:
                transfer = min(1.0, price_vector[fractional_index] * (1.0 - current[fractional_index]) / price_vector[index])
                candidate[index] -= transfer
                candidate[fractional_index] += price_vector[index] * transfer / price_vector[fractional_index]
            accepted = _accepted_neighbor(candidate, price_vector, budget_value)
            candidates[_key(accepted)] = accepted

    return [candidates[key] for key in sorted(candidates)]


def _validate_predicted_cost(predicted_cost: np.ndarray, prices: np.ndarray) -> np.ndarray:
    cost = np.asarray(predicted_cost, dtype=float)
    if cost.ndim != 1 or cost.shape != prices.shape or not np.all(np.isfinite(cost)):
        raise ValueError("predicted_cost must be finite and match prices")
    return cost.copy()


def _checked_gap(predicted_cost: np.ndarray, vertex: np.ndarray, nominal: np.ndarray) -> float:
    gap = float(predicted_cost @ (vertex - nominal))
    if gap < -1e-8:
        raise ValueError("negative predicted gap indicates a nonoptimal nominal vertex or invalid adjacency")
    return max(0.0, gap)


def local_margin(v_hat: np.ndarray, predicted_cost: np.ndarray, prices: np.ndarray, budget: float) -> float:
    """Compute the nominal vertex's local predicted-cost margin.

    For canonical nominal vertex ``v_hat``, this returns

    ``gamma = min_{v adjacent to v_hat} predicted_cost.T @ (v - v_hat)``.

    The nominal point must be optimal under ``predicted_cost``; a materially
    negative adjacent gap is rejected. Under the strict vertex assumptions,
    ``gamma`` is the first gap at which a second polyhedral piece can become
    active and is the quantity used by *Margin-certified regret refinement*
    (``thm:margin_refinement``).
    """
    nominal, price_vector, budget_value, _ = _normalise_and_classify(v_hat, prices, budget)
    cost = _validate_predicted_cost(predicted_cost, price_vector)
    gaps = [_checked_gap(cost, neighbor, nominal) for neighbor in adjacent_vertices(nominal, price_vector, budget_value)]
    if not gaps:
        raise ValueError("strict fractional-knapsack vertex has no adjacent vertices")
    return float(min(gaps))


def search_active_vertices(
    v_hat: np.ndarray,
    predicted_cost: np.ndarray,
    eta: float,
    prices: np.ndarray,
    budget: float,
    *,
    max_active_pieces: int | None = None,
    on_active_vertex: Callable[[int, float], None] | None = None,
) -> ActiveSearchResult:
    """Enumerate predicted near-optimal vertices by graph search.

    Starting at nominal minimizer ``v_hat``, the routine evaluates adjacent
    vertices and enqueues exactly those whose predicted gap is at most
    ``eta / 2`` (up to a scale-aware numerical allowance). The connectivity
    result ``prop:active_connectivity`` makes this traversal an exact
    implementation of the screening set in ``thm:screening`` when
    ``max_active_pieces`` is ``None``.

    Parameters
    ----------
    v_hat:
        Strict nominal vertex minimizing ``predicted_cost`` over the knapsack
        polytope.
    predicted_cost:
        Finite predicted cost vector in the minimization convention.
    eta:
        Nonnegative calibrated SPO+ radius; a vertex is active when its
        predicted gap does not exceed ``eta / 2``.
    prices, budget:
        Positive item prices and nonnegative knapsack capacity.
    max_active_pieces:
        Optional positive cap on returned active vertices. The cap is applied in
        deterministic gap/key priority order. If it stops a live frontier,
        ``result.truncated`` is true and the result is only a prefix.
    on_active_vertex:
        Optional progress callback invoked after each accepted vertex with its
        one-based active count and predicted gap.

    Returns
    -------
    ActiveSearchResult
        Ordered active vertices plus all unique gap evaluations needed to
        document the explored frontier.

    Notes
    -----
    Equal-gap vertices are ordered by canonical key. A raw cap can therefore
    split a gap plateau; certified tie-safe prefixes are constructed separately
    by :mod:`fk_anytime`.
    """
    nominal, price_vector, budget_value, _ = _normalise_and_classify(v_hat, prices, budget)
    cost = _validate_predicted_cost(predicted_cost, price_vector)
    if not np.isfinite(eta) or eta < 0.0:
        raise ValueError("eta must be finite and nonnegative")
    if max_active_pieces is not None and (
        isinstance(max_active_pieces, (bool, np.bool_))
        or not isinstance(max_active_pieces, Integral)
        or max_active_pieces <= 0
    ):
        raise ValueError("max_active_pieces must be a positive integer or None")
    active_limit = None if max_active_pieces is None else int(max_active_pieces)
    if on_active_vertex is not None and not callable(on_active_vertex):
        raise TypeError("on_active_vertex must be callable or None")
    eta_value = float(eta)
    threshold = eta_value / 2.0 + 1e-9 * max(1.0, abs(eta_value))
    nominal = _readonly(nominal)
    nominal_key = _key(nominal)
    evaluated: dict[VertexKey, float] = {nominal_key: 0.0}
    queue: list[tuple[float, VertexKey, np.ndarray]] = [(0.0, nominal_key, nominal)]
    active_vertices: list[np.ndarray] = []
    active_keys: list[VertexKey] = []
    truncated = False

    while queue:
        if active_limit is not None and len(active_vertices) >= active_limit:
            truncated = True
            break
        gap, key, current = heapq.heappop(queue)
        active_vertices.append(current)
        active_keys.append(key)
        for neighbor in adjacent_vertices(current, price_vector, budget_value):
            neighbor_key = _key(neighbor)
            if neighbor_key in evaluated:
                continue
            neighbor_gap = _checked_gap(cost, neighbor, nominal)
            evaluated[neighbor_key] = neighbor_gap
            if neighbor_gap <= threshold:
                heapq.heappush(queue, (neighbor_gap, neighbor_key, neighbor))
        if on_active_vertex is not None:
            on_active_vertex(len(active_vertices), float(gap))

    return ActiveSearchResult(
        vertices=tuple(active_vertices),
        canonical_keys=tuple(active_keys),
        evaluated_gaps=tuple(sorted(evaluated.items())),
        truncated=truncated,
    )
