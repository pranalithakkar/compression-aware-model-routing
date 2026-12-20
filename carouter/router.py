"""Routers over a cost-ordered list of variants (cheapest first).

CorrectnessRouter: one binary classifier per variant estimating
    p_v(x) = P(variant v answers x correctly).
    route(x, tau) = cheapest v with p_v(x) >= tau, else the most expensive.

CheapestLabelRouter: one multi-class classifier on the cheapest-correct label.
    route(x)      = argmax class
    route(x, tau) = cheapest v with P(label <= v | x) >= tau   (Pareto knob)

Sweeping tau traces an accuracy-vs-cost curve for either router.

Utility policy (both routers, via p_correct): pick argmax_v p_v(x) - lam * c_v,
with c_v the measured mean cost of v normalized to the most expensive variant.
Unlike the cheapest-first threshold, this can prefer a middle variant
(e.g. INT4 over 1.5B) when the 1.5B is only marginally likely to succeed.
"""
from __future__ import annotations

import numpy as np
import warnings

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Hyperparameter grids, searched by cross-validated log loss (calibration
# matters: routing thresholds act directly on predicted probabilities).
GRIDS = {
    "logreg": {"logisticregression__C": [1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]},
    "mlp": {"mlpclassifier__hidden_layer_sizes": [(64,), (256,)],
            "mlpclassifier__alpha": [1e-4, 1e-3, 1e-2]},
}


def make_clf(kind="logreg", seed=0):
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000))
    if kind == "mlp":
        return make_pipeline(StandardScaler(),
                             MLPClassifier((256,), alpha=1e-3, early_stopping=True,
                                           max_iter=500, random_state=seed))
    raise ValueError(kind)


def fit_clf(X, y, kind="logreg", seed=0, tune=False, cv=3):
    """Fit a classifier; with tune=True pick hyperparameters by stratified CV
    log loss on (X, y) only. Falls back to defaults if CV is impossible
    (e.g. a class with fewer than `cv` examples). Returns (model, params)."""
    base = make_clf(kind, seed)
    if tune:
        _, counts = np.unique(y, return_counts=True)
        if counts.min() >= cv:
            gs = GridSearchCV(base, GRIDS[kind], scoring="neg_log_loss", n_jobs=1,
                              cv=StratifiedKFold(cv, shuffle=True, random_state=seed))
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    gs.fit(X, y)
                return gs.best_estimator_, {k.split("__")[1]: v for k, v in gs.best_params_.items()}
            except ValueError:
                pass
    return base.fit(X, y), "default"


class _Const:
    def __init__(self, p): self.p = p
    def predict_proba(self, X): return np.tile([1 - self.p, self.p], (len(X), 1))


def route_utility(order, Pc, costs, lam):
    c = np.array([costs[v] for v in order], dtype=float)
    c = c / c.max()
    return np.array(order)[(Pc - lam * c[None, :]).argmax(1)]


class CorrectnessRouter:
    def __init__(self, order, kind="logreg", seed=0, tune=False):
        self.order, self.kind, self.seed, self.tune = list(order), kind, seed, tune

    def fit(self, X, correct: dict):
        self.models, self.params = {}, {}
        for v in self.order:
            y = np.asarray(correct[v]).astype(int)
            if y.min() == y.max():
                self.models[v], self.params[v] = _Const(float(y.mean())), "constant"
            else:
                self.models[v], self.params[v] = fit_clf(X, y, self.kind, self.seed, self.tune)
        return self

    def proba(self, X):
        return np.stack([self.models[v].predict_proba(X)[:, 1] for v in self.order], 1)

    p_correct = proba

    def route(self, X, tau=0.5, P=None):
        P = self.proba(X) if P is None else P
        ok = P >= tau
        idx = np.where(ok.any(1), ok.argmax(1), len(self.order) - 1)
        return np.array(self.order)[idx]


class CheapestLabelRouter:
    def __init__(self, order, kind="logreg", seed=0, tune=False):
        self.order, self.kind, self.seed, self.tune = list(order), kind, seed, tune

    def fit(self, X, labels):
        y = np.array([self.order.index(l) for l in labels])
        self.present = np.unique(y)
        self.m, self.params = fit_clf(X, y, self.kind, self.seed, self.tune)
        return self

    def proba(self, X):
        P = np.zeros((len(X), len(self.order)))
        P[:, self.present] = self.m.predict_proba(X)
        return P

    def p_correct(self, X):
        """P(some variant at or below v is the cheapest correct) ~ P(v correct),
        assuming success is nested in model capability."""
        return np.cumsum(self.proba(X), 1)

    def route(self, X, tau=None, P=None):
        P = self.proba(X) if P is None else P
        if tau is None:
            idx = P.argmax(1)
        else:
            ok = np.cumsum(P, 1) >= tau
            idx = np.where(ok.any(1), ok.argmax(1), len(self.order) - 1)
        return np.array(self.order)[idx]
