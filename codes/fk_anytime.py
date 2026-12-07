"""Certified gap-ordered truncation of a complete active-piece search.

The paper's *Certified gap-ordered truncation*
(``cor:gap-ordered-truncation``) orders active vertices by their predicted gap
from the nominal solution and retains a prefix. A valid prefix must include the
entire plateau at its boundary: splitting vertices with numerically equal gaps
would make the result depend on an arbitrary canonical-key tie-break rather
than on the mathematical sublevel set. This module turns a complete
``ActiveSearchResult`` into such immutable, tie-safe prefixes and records the
effective prefix size used by downstream anytime certification.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .fk_adjacency import ActiveSearchResult, VertexKey


def gap_tolerance(left: float, right: float) -> float:
    """Return the symmetric scale-aware tolerance for one gap comparison.

    Two gaps are treated as belonging to the same plateau when their absolute
    difference does not exceed this tolerance.
    """
    return 1e-9 * max(1.0, abs(float(left)), abs(float(right)))


def _validate_ordered_gaps(gaps: np.ndarray) -> np.ndarray:
    values = np.asarray(gaps, dtype=float)
    if (
        values.ndim != 1
        or values.size == 0
        or not np.all(np.isfinite(values))
        or np.any(values < 0.0)
    ):
        raise ValueError("ordered_gaps must be a nonempty finite nonnegative vector")
    for left, right in zip(values[:-1], values[1:]):
        if right < left - gap_tolerance(left, right):
            raise ValueError("ordered_gaps must be nondecreasing")
    return values.copy()


def tie_safe_prefix_length(ordered_gaps: np.ndarray, requested_k: int) -> int:
    """Expand a requested prefix through its complete boundary-gap plateau.

    ``ordered_gaps`` must be finite, nonnegative, nonempty, and nondecreasing up
    to :func:`gap_tolerance`. If ``requested_k`` exceeds the active-set size, the
    full set is returned. Otherwise the boundary advances past every subsequent
    gap numerically tied with gap ``requested_k - 1``.

    Returns
    -------
    int
        Effective prefix length, always between one and the number of gaps.
    """
    gaps = _validate_ordered_gaps(ordered_gaps)
    if (
        isinstance(requested_k, (bool, np.bool_))
        or not isinstance(requested_k, Integral)
        or requested_k <= 0
    ):
        raise ValueError("requested_k must be a positive integer")
    boundary = min(int(requested_k), gaps.size)
    tau = float(gaps[boundary - 1])
    while (
        boundary < gaps.size
        and abs(float(gaps[boundary]) - tau)
        <= gap_tolerance(float(gaps[boundary]), tau)
    ):
        boundary += 1
    return boundary


def ordered_search_gaps(
    search: ActiveSearchResult,
    predicted_cost: np.ndarray,
    nominal_vertex: np.ndarray,
) -> np.ndarray:
    """Recompute gaps in the priority order of a complete active search.

    Recomputing from the stored vertices supplies an independent consistency
    check on the traversal order. Tiny negative roundoff is snapped to zero;
    materially negative or decreasing gaps are rejected. Truncated searches are
    not accepted because ``cor:gap-ordered-truncation`` requires the full active
    ordering before a certified prefix is selected.
    """
    if not isinstance(search, ActiveSearchResult) or search.truncated:
        raise ValueError("search must be a complete ActiveSearchResult")
    predicted = np.asarray(predicted_cost, dtype=float)
    nominal = np.asarray(nominal_vertex, dtype=float)
    if (
        predicted.ndim != 1
        or nominal.shape != predicted.shape
        or not np.all(np.isfinite(predicted))
        or not np.all(np.isfinite(nominal))
        or any(vertex.shape != predicted.shape for vertex in search.vertices)
    ):
        raise ValueError("predicted_cost, nominal_vertex, and search vertices must align")
    gaps = np.asarray(
        [float(predicted @ (vertex - nominal)) for vertex in search.vertices],
        dtype=float,
    )
    small_negative = (gaps < 0.0) & (
        np.abs(gaps) <= np.asarray([gap_tolerance(value, 0.0) for value in gaps])
    )
    gaps[small_negative] = 0.0
    return _validate_ordered_gaps(gaps)


@dataclass(frozen=True)
class GapBlockPrefix:
    """One immutable active-set prefix after boundary-tie expansion.

    ``requested_k`` is the user-requested budget and ``effective_k`` includes
    any additional vertices tied at the boundary gap ``tau``. ``canonical_keys``
    and ``gaps`` retain precisely that effective prefix. ``next_gap_separated``
    certifies either that the full active set was reached or that the first
    omitted gap is strictly larger than ``tau`` under the numerical convention.
    """

    requested_k: int
    effective_k: int
    tau: float
    total_active_count: int
    canonical_keys: tuple[VertexKey, ...]
    gaps: tuple[float, ...]
    next_gap_separated: bool

    def __post_init__(self) -> None:
        if (
            isinstance(self.requested_k, (bool, np.bool_))
            or not isinstance(self.requested_k, Integral)
            or self.requested_k <= 0
        ):
            raise ValueError("requested_k must be a positive integer")
        if (
            isinstance(self.effective_k, (bool, np.bool_))
            or not isinstance(self.effective_k, Integral)
            or self.effective_k <= 0
            or self.effective_k > self.total_active_count
        ):
            raise ValueError("effective_k must lie in the active-set range")
        if len(self.canonical_keys) != self.effective_k or len(self.gaps) != self.effective_k:
            raise ValueError("prefix keys and gaps must match effective_k")
        if not np.isfinite(self.tau) or self.tau < 0.0:
            raise ValueError("tau must be finite and nonnegative")
        if not self.next_gap_separated:
            raise ValueError("a prefix may not split an equal-gap plateau")

    @property
    def tie_expansion(self) -> int:
        return self.effective_k - min(self.requested_k, self.total_active_count)

    @property
    def full_set_reached(self) -> bool:
        return self.effective_k == self.total_active_count


def gap_block_prefix(
    search: ActiveSearchResult,
    predicted_cost: np.ndarray,
    nominal_vertex: np.ndarray,
    requested_k: int,
) -> GapBlockPrefix:
    """Construct a deterministic prefix satisfying certified truncation.

    Parameters
    ----------
    search:
        Complete, untruncated active search from :func:`search_active_vertices`.
    predicted_cost, nominal_vertex:
        Vectors used to independently recompute every ordered predicted gap.
    requested_k:
        Positive target number of active pieces before boundary-tie expansion.

    Returns
    -------
    GapBlockPrefix
        Prefix evidence for ``cor:gap-ordered-truncation``, including the
        effective size, boundary gap, ordered keys, and separation check.
    """
    gaps = ordered_search_gaps(search, predicted_cost, nominal_vertex)
    effective_k = tie_safe_prefix_length(gaps, requested_k)
    tau = float(gaps[effective_k - 1])
    separated = (
        effective_k == gaps.size
        or float(gaps[effective_k])
        > tau + gap_tolerance(float(gaps[effective_k]), tau)
    )
    return GapBlockPrefix(
        requested_k=int(requested_k),
        effective_k=effective_k,
        tau=tau,
        total_active_count=gaps.size,
        canonical_keys=search.canonical_keys[:effective_k],
        gaps=tuple(float(value) for value in gaps[:effective_k]),
        next_gap_separated=bool(separated),
    )
