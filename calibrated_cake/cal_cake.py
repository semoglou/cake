"""Rank-preserving calibration of CAKE scores for ensemble reproducibility.

The original CAKE API is re-exported unchanged. This module adds monotone
calibration, not a new clustering confidence ranking. See cal_cake_readme.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression

from cake_ensemble import (
    sil_samples, sil_samples_stats, align_labels, pairwise_stability,
    cake, consensus_labels, kmeans_ensemble, cake_with_consensus,
)

__all__ = [
    "sil_samples", "sil_samples_stats", "align_labels", "pairwise_stability",
    "cake", "consensus_labels", "kmeans_ensemble", "cake_with_consensus",
    "Calibrator", "fit_calibrator", "predict_calibrated", "rank_indices",
    "fit_reproducibility_calibrator", "fit_kmeans_calibrator",
    "reproducibility_outcomes", "cal_cake", "cal_cake_with_consensus",
]

EPS = 1e-6
# The small increasing component reduces flat regions without substituting an
# arbitrary jitter or a different confidence score. Use rank_indices for the
# exact original ordering, including numerical ties.
RANK_BLEND = 1e-5
CANDIDATES = ("constant", "platt", "logit", "beta", "isotonic", "bins8", "bins15", "blend")
DEFAULT_METHOD = "blend"


# Validate rather than silently clip invalid upstream scores; clipping would
# conceal configuration errors.
def _scores(scores):
    a = np.asarray(scores, dtype=float)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
        raise ValueError("scores must be a nonempty finite vector in [0, 1]")
    return a


# Each column represents one complete fresh ensemble, not one individual
# clustering run. Equal column counts allow point-wise averaging without
# changing the objective.
def _trials(outcomes, n):
    a = np.asarray(outcomes, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.shape[0] != n or not a.shape[1] or not np.isfinite(a).all():
        raise ValueError("outcomes must have shape (n_points, n_trials)")
    if np.any((a != 0) & (a != 1)):
        raise ValueError("outcomes must be binary, not CAKE scores or vote fractions")
    return a


# Construct increasing basis functions. Clipping is needed only for
# logarithms at the endpoints.
def _features(x, method):
    z = np.clip(x, EPS, 1 - EPS)
    if method == "platt":
        return x[:, None]
    if method == "logit":
        return (np.log(z) - np.log1p(-z))[:, None]
    if method == "beta":
        # Both columns are increasing; nonnegative coefficients ensure
        # monotonicity on the entire score domain.
        return np.column_stack((np.log(z), -np.log1p(-z)))
    raise ValueError("unknown parametric method")


@dataclass(frozen=True)
class Calibrator:
    """A fitted, pickleable monotone probability map.

    selected_method records the inner-CV choice if method="auto" was used.
    signature binds convenience fits to the CAKE/consensus configuration.
    """
    method: str
    parameters: tuple
    selected_method: Optional[str] = None
    signature: Optional[Tuple[str, str, bool, str]] = None

    def _base(self, x):
        m, p = self.method, self.parameters
        if m == "constant":
            return np.full(x.shape, p[0], float)
        if m in ("platt", "logit", "beta"):
            return expit(p[0] + _features(x, m) @ p[1])
        if m in ("isotonic", "bins8", "bins15"):
            return np.interp(x, p[0], p[1])
        if m == "blend":
            return np.mean([model._base(x) for model in p], axis=0)
        raise ValueError("invalid fitted calibrator")

    def predict(self, scores):
        x = _scores(scores)
        # Bound probabilities for finite log loss; the small identity blend
        # discourages plateaus without changing the original CAKE score.
        p = np.clip(self._base(x), EPS, 1 - EPS)
        return (1 - RANK_BLEND) * p + RANK_BLEND * (EPS + (1 - 2 * EPS) * x)


# Fit one candidate using only calibration outcomes. The point-wise event
# fraction is sufficient for the Bernoulli log-loss because every row has
# the same number of trials.
def _fit(x, y, method):
    n, b = y.shape
    q = y.mean(axis=1)
    # Jeffreys-style smoothing prevents exact zero/one prevalence estimates.
    prior = (y.sum() + .5) / (n * b + 1)
    if method == "constant" or np.unique(x).size == 1 or np.all(y == y.flat[0]):
        return Calibrator("constant", (float(prior),))
    if method in ("platt", "logit", "beta"):
        f = _features(x, method)
        # Standardizing is an increasing transform of each feature; it
        # makes one small ridge penalty comparable across formulations.
        center = f.mean(axis=0)
        scale = np.maximum(f.std(axis=0), 1e-8)
        f = (f - center) / scale
        ridge = 1e-4

        # Stable softplus form of cross-entropy, with analytic gradient.
        # Nonnegative slopes enforce monotonicity; the intercept is free.
        def objective(theta):
            eta = theta[0] + f @ theta[1:]
            r = expit(eta) - q
            value = np.mean(np.logaddexp(0., eta) - q * eta) + ridge * np.dot(theta[1:], theta[1:]) / 2
            grad = np.r_[r.mean(), f.T @ r / n + ridge * theta[1:]]
            return value, grad

        result = minimize(objective, np.r_[np.log(prior / (1 - prior)), np.zeros(f.shape[1])],
                          jac=True, method="L-BFGS-B",
                          bounds=[(-40., 40.)] + [(0., 40.)] * f.shape[1],
                          options={"ftol": 1e-12, "maxiter": 300})
        if not result.success or not np.isfinite(result.x).all():
            raise RuntimeError("monotone calibration optimization failed: " + str(result.message))
        coef = result.x[1:] / scale
        return Calibrator(method, (float(result.x[0] - center @ coef), coef))
    if method in ("isotonic", "bins8", "bins15"):
        if method == "isotonic":
            xs, qs, weights = x, q, np.full(n, b, float)
        else:
            # Tied original scores are never divided between bins.
            edges = np.unique(np.quantile(x, np.linspace(0, 1, int(method[4:]) + 1)))
            ids = np.searchsorted(edges[1:-1], x, side="right")
            groups = np.unique(ids)
            xs = np.asarray([x[ids == g].mean() for g in groups])
            weights = np.asarray([(ids == g).sum() * b for g in groups], float)
            qs = np.asarray([q[ids == g].mean() for g in groups])
        # Gentle shrinkage to the development prevalence, before monotone fit.
        qs = (qs * weights + .5 * prior) / (weights + .5)
        model = IsotonicRegression(increasing=True, y_min=EPS, y_max=1-EPS, out_of_bounds="clip")
        model.fit(xs, qs, sample_weight=weights + .5)
        return Calibrator(method, (model.X_thresholds_.copy(), model.y_thresholds_.copy()))
    if method == "blend":
        return Calibrator(method, tuple(_fit(x, y, m) for m in ("platt", "beta", "bins8", "bins15")))
    raise ValueError("method must be one of " + ", ".join(CANDIDATES + ("auto",)))


# Average Bernoulli cross-entropy over points and trials; do not score the
# event fractions as if they were binary observations.
def _loss(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    q = y.mean(axis=1)
    return float(-np.mean(q * np.log(p) + (1 - q) * np.log1p(-p)))


# The default is fixed from the development benchmark. Automatic selection
# is optional and must remain inside the calibration split.
def fit_calibrator(scores, outcomes, method=DEFAULT_METHOD, *, random_state=1):
    """Fit P(binary outcome=1 | CAKE score) on calibration points.

    outcomes has shape (n_points, n_independent_trials); a binary vector is
    also accepted for externally supplied targets. "auto" selects a model
    by inner CV that holds out both points and trial columns when possible.
    A fixed blend is the default; outer test outcomes are never used here.
    """
    x = _scores(scores)
    y = _trials(outcomes, len(x))
    if method != "auto":
        if method not in CANDIDATES:
            raise ValueError("unknown calibration method")
        return _fit(x, y, method)
    if len(x) < 6:
        return Calibrator("blend", _fit(x, y, "blend").parameters, "blend") if np.unique(x).size > 1 and not np.all(y == y.flat[0]) else _fit(x, y, "blend")
    rng = np.random.default_rng(random_state)
    rows = np.array_split(rng.permutation(len(x)), 3)
    columns = np.array_split(rng.permutation(y.shape[1]), min(3, y.shape[1]))
    losses = {m: [] for m in CANDIDATES}
    # Cross row folds with trial folds to assess both sources of variation.
    # With one trial, only row holdout is possible.
    for i, rv in enumerate(rows):
        rt = np.concatenate([r for j, r in enumerate(rows) if i != j])
        for j, cv in enumerate(columns):
            ct = np.concatenate([c for k, c in enumerate(columns) if j != k]) if len(columns) > 1 else cv
            for m in CANDIDATES:
                p = _fit(x[rt], y[np.ix_(rt, ct)], m).predict(x[rv])
                losses[m].append(_loss(p, y[np.ix_(rv, cv)]))
    best = min(CANDIDATES, key=lambda m: np.mean(losses[m]))
    fitted = _fit(x, y, best)
    return Calibrator(fitted.method, fitted.parameters, best)


# Apply a fitted map without refitting or consuming any new ensemble
# outcomes.
def predict_calibrated(scores, calibrator):
    return calibrator.predict(scores)


# Use the original score for exact ordering; finite precision can create
# ties even in an increasing probability map.
def rank_indices(scores, *, descending=True):
    """Exact CAKE ordering: stable original-index tie break, no label input."""
    a = _scores(scores)
    return np.argsort(-a if descending else a, kind="stable")


# Encode arbitrary label values into contiguous integers for efficient
# contingency tables; labels themselves have no ordinal meaning.
def _encode_runs(labels_list):
    labs = [np.asarray(a) for a in labels_list]
    if len(labs) < 2 or not labs or labs[0].ndim != 1 or not labs[0].size:
        raise ValueError("expected >=2 nonempty 1D partitions")
    if any(a.ndim != 1 or a.shape != labs[0].shape for a in labs):
        raise ValueError("all partitions must be 1D with the same length")
    encoded = [np.unique(a, return_inverse=True) for a in labs]
    k = len(encoded[0][0])
    if k < 2 or any(len(u) != k for u, _ in encoded):
        raise ValueError("all partitions must have the same number of clusters >=2")
    return [u for u, _ in encoded], np.asarray([v for _, v in encoded], dtype=np.int64)


# Maximize overlap rather than compare raw label identifiers. The mapping is
# directed from candidate b to reference a.
def _assignment(a, b, k):
    c = np.bincount(a * k + b, minlength=k*k).reshape(k, k)
    row, col = linear_sum_assignment(-c)
    mapping = np.empty(k, dtype=np.int64)
    mapping[col] = row
    return mapping, c[row, col].sum()


# Avoid repeatedly building expensive tabular contingency matrices. Preserve
# upstream medoid selection and voting tie conventions.
def _fast_consensus(labels_list, method="medoid"):
    """Equivalent upstream consensus, with encoded counts and vectorized voting.

    Only used for repeated target ensembles; the public source API and
    reference CAKE score remain the upstream implementation.
    """
    values, a = _encode_runs(labels_list)
    r, n = a.shape
    k = len(values[0])
    if method not in ("medoid", "best_ref"):
        raise ValueError("consensus method must be medoid or best_ref")
    if method == "medoid":
        agreements = np.zeros((r, r), float)
        for i in range(r):
            for j in range(i + 1, r):
                _, count = _assignment(a[i], a[j], k)
                agreements[i, j] = agreements[j, i] = count / n
        candidates = [int(np.argmax([np.mean(np.delete(agreements[i], i)) for i in range(r)]))]
    else:
        candidates = range(r)
    best = None
    ix = np.arange(n)
    for i in candidates:
        counts = np.zeros((n, k), dtype=np.int32)
        for j in range(r):
            z = a[j] if j == i else _assignment(a[i], a[j], k)[0][a[j]]
            counts[ix, z] += 1
        # Voting is performed in the candidate reference label space.
        winners = counts.argmax(axis=1)  # upstream: smallest label in ties
        strength = counts[ix, winners] / r
        objective = strength.mean()
        if best is None or objective > best[0]:
            best = (objective, values[i][winners], strength, i)
    return best[1:]


# Explicit index validation prevents duplicate rows from accidentally
# changing the weight of the calibration or matching sample.
def _indices(indices, n, name):
    v = np.asarray(indices)
    if v.ndim != 1 or v.dtype.kind not in "iu" or not len(v):
        raise ValueError(f"{name} must be a nonempty integer index vector")
    if np.any((v < 0) | (v >= n)) or len(np.unique(v)) != len(v):
        raise ValueError(f"{name} contains duplicate or out-of-range indices")
    return v.astype(np.int64)


# Estimate the label permutation on anchors only; the remaining rows are not
# used to optimize the matching.
def _anchor_matches(ref, candidate, anchor):
    # All label classes are encoded on the full vectors, but Hungarian
    # matching uses ONLY anchor rows. Unmatched candidate classes are failures.
    u, a = np.unique(ref, return_inverse=True)
    v, b = np.unique(candidate, return_inverse=True)
    counts = np.bincount(a[anchor] * len(v) + b[anchor],
                         minlength=len(u)*len(v)).reshape(len(u), len(v))
    row, col = linear_sum_assignment(-counts)
    mapping = np.full(len(v), -1, dtype=int)
    # A class pair with no anchor evidence is not identifiable. Treat it
    # as unmatched, rather than silently inventing a permutation.
    observed = counts[row, col] > 0
    mapping[col[observed]] = row[observed]
    return a == mapping[b]


# Keep the reference fixed across trials. Comparing two fresh consensuses
# instead would define a different probability.
def reproducibility_outcomes(reference_consensus, trial_ensembles, anchor_indices, *,
                             consensus_method="medoid", n_runs=None):
    """Binary point-by-trial agreement of fresh consensus partitions.

    trial_ensembles must be independent, complete ensembles generated with
    the same recipe and run count as the reference. No calibration or test
    rows are used for matching unless they are improperly supplied as anchors.
    """
    ref = np.asarray(reference_consensus)
    if ref.ndim != 1 or not ref.size:
        raise ValueError("reference_consensus must be a nonempty vector")
    anchor = _indices(anchor_indices, len(ref), "anchor_indices")
    outcomes = []
    for trial in trial_ensembles:
        if n_runs is not None and len(trial) != n_runs:
            raise ValueError("trial ensemble must have the reference run count")
        c, _, _ = _fast_consensus(trial, consensus_method)
        if c.shape != ref.shape:
            raise ValueError("trial partitions must refer to the same points in the same order")
        outcomes.append(_anchor_matches(ref, c, anchor))
    if not outcomes:
        raise ValueError("at least one independent trial ensemble is required")
    return np.column_stack(outcomes)


# Separate matching and probability fitting to avoid optimizing the
# permutation on the same rows used to fit the map.
def fit_reproducibility_calibrator(scores, reference_consensus, trial_ensembles,
                                   anchor_indices, calibration_indices, *,
                                   consensus_method="medoid", n_runs=None,
                                   calibration_method=DEFAULT_METHOD, random_state=1):
    """Fit on calibration rows, using disjoint anchor rows for label matching."""
    x = _scores(scores)
    if np.asarray(reference_consensus).shape != x.shape:
        raise ValueError("reference_consensus and scores must have the same shape")
    anchor = _indices(anchor_indices, len(x), "anchor_indices")
    cal = _indices(calibration_indices, len(x), "calibration_indices")
    if np.intersect1d(anchor, cal).size:
        raise ValueError("anchor and calibration indices must be disjoint")
    y = reproducibility_outcomes(reference_consensus, trial_ensembles, anchor,
                                 consensus_method=consensus_method, n_runs=n_runs)
    return fit_calibrator(x[cal], y[cal], calibration_method, random_state=random_state)


# Convenience adapter for KMeans. Independent seed streams are generated for
# the row split and complete trial ensembles.
def fit_kmeans_calibrator(X, labels_list, *, n_clusters=None, n_repeats=5,
                          cake_method="product", consensus_method="medoid",
                          approximation=False, centers_list=None, geom_norm="clip",
                          anchor_indices=None, calibration_indices=None,
                          calibration_method=DEFAULT_METHOD, random_state=12345,
                          **kmeans_kwargs):
    """Fit using independently seeded KMeans ensembles on the same X.

    IMPORTANT: reference labels_list must be generated independently of
    random_state, with the same KMeans parameters as kmeans_kwargs.
    If no split is supplied, use 25% anchors and 40% calibration rows.
    Remaining rows are not used in fitting the map. This is transductive.
    """
    X = np.asarray(X)
    labels_list = list(labels_list)
    vals, _ = _encode_runs(labels_list)
    k = len(vals[0])
    if n_clusters is not None and n_clusters != k:
        raise ValueError("n_clusters must match reference partitions")
    if not isinstance(n_repeats, (int, np.integer)) or n_repeats < 1:
        raise ValueError("n_repeats must be a positive integer")
    if X.ndim != 2 or len(X) < 8:
        raise ValueError("X must contain at least eight points")
    if any(a in kmeans_kwargs for a in ("n_runs", "return_models")):
        raise ValueError("n_runs and return_models are controlled by this function")
    if (anchor_indices is None) != (calibration_indices is None):
        raise ValueError("supply both anchor_indices and calibration_indices, or neither")
    root = np.random.SeedSequence(random_state)
    rng = np.random.default_rng(root.spawn(1)[0])
    if anchor_indices is None:
        order = rng.permutation(len(X))
        a, b = max(1, int(.25 * len(X))), max(1, int(.4 * len(X)))
        anchor_indices, calibration_indices = order[:a], order[a:a+b]
    s, c, *_ = cake_with_consensus(X, labels_list, cake_method, consensus_method,
                                   approximation, centers_list, geom_norm)
    def trials():
        for seed in root.spawn(n_repeats):
            runs, _, _ = kmeans_ensemble(X, k, n_runs=len(labels_list),
                                         random_state=int(seed.generate_state(1)[0]),
                                         **kmeans_kwargs)
            yield runs
    model = fit_reproducibility_calibrator(s, c, trials(), anchor_indices, calibration_indices,
                                           consensus_method=consensus_method, n_runs=len(labels_list),
                                           calibration_method=calibration_method,
                                           random_state=int(rng.integers(2**31-1)))
    return Calibrator(model.method, model.parameters, model.selected_method,
                      (cake_method, consensus_method, bool(approximation), geom_norm))


# Guard against obvious score-definition mismatches. This is not a
# fingerprint of the dataset, reference ensemble or clustering recipe.
def _check_signature(calibrator, method, consensus_method, approximation, geom_norm):
    sig = calibrator.signature
    if sig is not None and (sig[0], sig[2], sig[3]) != (method, bool(approximation), geom_norm):
        raise ValueError("calibrator was fitted with a different CAKE score configuration")
    if sig is not None and consensus_method is not None and sig[1] != consensus_method:
        raise ValueError("calibrator was fitted with a different consensus method")


# Delegate all original score calculations to upstream CAKE. Append a column
# rather than replace any existing return value.
def cal_cake(X, labels_list, method="product", approximation=False,
             centers_list=None, geom_norm="clip", *, calibrator):
    """Same four outputs as cake(); append 'Calibrated Probability' to summary."""
    _check_signature(calibrator, method, None, approximation, geom_norm)
    s, st, g, summary = cake(X, labels_list, method, approximation, centers_list, geom_norm)
    summary = summary.copy()
    summary["Calibrated Probability"] = calibrator.predict(s)
    return s, st, g, summary


# Preserve the upstream seven-element return contract, including consensus
# labels and vote strengths.
def cal_cake_with_consensus(X, labels_list, cake_method="product",
                            consensus_method="medoid", approximation=False,
                            centers_list=None, geom_norm="clip", *, calibrator):
    """Same seven outputs as cake_with_consensus(); append probability to summary."""
    _check_signature(calibrator, cake_method, consensus_method, approximation, geom_norm)
    s, c, v, st, g, summary, i = cake_with_consensus(
        X, labels_list, cake_method, consensus_method, approximation, centers_list, geom_norm)
    summary = summary.copy()
    summary["Calibrated Probability"] = calibrator.predict(s)
    return s, c, v, st, g, summary, i
