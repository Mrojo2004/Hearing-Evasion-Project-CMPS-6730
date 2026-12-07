# -*- coding: utf-8 -*-
"""Evaluation and statistical analysis.

- macro-F1 and per-class reports
- grouped k-fold cross-validation (folds split by hearing)
- inter-annotator agreement (Cohen's kappa)
- prediction-powered inference (PPI; Angelopoulos et al., 2023): combine model
  predictions on the full corpus with hand labels on a sample, so that the
  model's systematic errors do not bias the party-alignment estimate.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from . import LABELS, SEED
from .models import to_index


def macro_f1(y_true, proba_or_pred):
    pred = proba_or_pred.argmax(1) if np.ndim(proba_or_pred) == 2 else proba_or_pred
    return f1_score(to_index(y_true), pred, average="macro", labels=[0, 1, 2])


def report(y_true, proba):
    yt, yp = to_index(y_true), proba.argmax(1)
    cm = pd.DataFrame(confusion_matrix(yt, yp, labels=[0, 1, 2]), index=LABELS, columns=LABELS)
    text = classification_report(yt, yp, labels=[0, 1, 2], target_names=LABELS, digits=3, zero_division=0)
    return text, cm


def grouped_folds(df, k=5, seed=SEED):
    """Stratified k folds with every hearing kept inside a single fold."""
    skf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(skf.split(df, df["label"], groups=df["hearing"]))


def cross_validate(df, make_model, folds, fit_kwargs=None, verbose=True):
    """Out-of-fold probabilities and per-fold macro-F1 for a model factory.

    make_model: function () -> fresh model with fit(q, a, y) and predict_proba(q, a).
    """
    oof = np.zeros((len(df), len(LABELS)))
    scores = []
    for i, (tr, te) in enumerate(folds):
        m = make_model()
        m.fit(df.q.iloc[tr].tolist(), df.a.iloc[tr].tolist(), df.label.iloc[tr].tolist(), **(fit_kwargs or {}))
        oof[te] = m.predict_proba(df.q.iloc[te].tolist(), df.a.iloc[te].tolist())
        scores.append(macro_f1(df.label.iloc[te], oof[te]))
        if verbose:
            print(f"  fold {i + 1}: macro-F1 = {scores[-1]:.3f}")
    return oof, np.array(scores)


def summarize_cv(name, scores, oof, y):
    return dict(model=name, mean_f1=scores.mean(), sd_f1=scores.std(ddof=1), pooled_f1=macro_f1(y, oof))


def kappa(labels_a, labels_b):
    """Cohen's kappa between two annotators (pairs both labeled, any shared label set)."""
    return cohen_kappa_score(labels_a, labels_b)


# ------------------------------------------------------------ prediction-powered inference

def ppi_mean(yhat_unlabeled, yhat_labeled, y_labeled, z=1.96):
    """PPI estimate of a mean: model average on the corpus, corrected by the labeled-sample error."""
    yhat_u, yhat_l, y_l = map(np.asarray, (yhat_unlabeled, yhat_labeled, y_labeled))
    rect = yhat_l - y_l
    est = yhat_u.mean() - rect.mean()
    se = np.sqrt(yhat_u.var(ddof=1) / len(yhat_u) + rect.var(ddof=1) / len(rect))
    return est, se, (est - z * se, est + z * se)


def ppi_group_difference(corpus, labeled, pred_col, true_col, group_col="aligned"):
    """PPI-corrected evasion rate in each group and the difference (group 0 minus group 1).

    Labeled pairs were sampled separately within each alignment group, so the
    correction is computed within each group.
    """
    out = {}
    for g in (0, 1):
        u, l = corpus[corpus[group_col] == g], labeled[labeled[group_col] == g]
        out[g] = ppi_mean(u[pred_col], l[pred_col], l[true_col])
    diff = out[0][0] - out[1][0]
    se = np.sqrt(out[0][1] ** 2 + out[1][1] ** 2)
    return out, (diff, se, (diff - 1.96 * se, diff + 1.96 * se))


def ppi_ols(corpus, labeled, pred_col, true_col, covariates, cluster_col="hearing"):
    """PPI linear-probability regression with cluster-robust standard errors.

    beta_PP = beta(X_corpus, yhat_corpus) - beta(X_labeled, yhat_labeled - y_labeled)
    The two pieces come from independent samples, so their covariances add.
    Returns a DataFrame with estimate, SE, 95% CI, and the naive (prediction-only) estimate.
    """
    import statsmodels.api as sm

    def design(df):
        X = pd.get_dummies(df[covariates], drop_first=True, dtype=float)
        return sm.add_constant(X, has_constant="add")

    Xu = design(corpus)
    Xl = design(labeled).reindex(columns=Xu.columns, fill_value=0.0)
    keep = Xl.columns[(Xl != 0).any() | (Xl.columns == "const")]   # drop dummies absent from the labeled sample
    Xu, Xl = Xu[keep], Xl[keep]

    fit_u = sm.OLS(corpus[pred_col].values, Xu).fit(cov_type="cluster", cov_kwds={"groups": corpus[cluster_col].values})
    rect = labeled[pred_col].values - labeled[true_col].values
    fit_r = sm.OLS(rect, Xl).fit(cov_type="cluster", cov_kwds={"groups": labeled[cluster_col].values})

    beta = fit_u.params - fit_r.params
    se = np.sqrt(np.diag(fit_u.cov_params()) + np.diag(fit_r.cov_params()))
    return pd.DataFrame({"naive_estimate": fit_u.params, "ppi_estimate": beta, "se": se,
                         "ci_low": beta - 1.96 * se, "ci_high": beta + 1.96 * se})
