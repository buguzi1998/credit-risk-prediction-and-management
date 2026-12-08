"""Matplotlib figures shared by the dashboard and the PDF report."""
from __future__ import annotations

from typing import Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import RISK_LEVELS, feature_label
from .evaluation import EvaluationResult

RISK_COLOURS = {"Low": "#2e9e5b", "Medium": "#e0a526", "High": "#d64545"}


def _fig(w: float = 5.2, h: float = 3.8):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def plot_roc(results: Dict[str, EvaluationResult]):
    fig, ax = _fig()
    for name, r in results.items():
        ax.plot(r.fpr, r.tpr, label=f"{name} ({r.metrics['ROC-AUC']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="No skill")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_pr(results: Dict[str, EvaluationResult], base_rate: float):
    fig, ax = _fig()
    for name, r in results.items():
        ax.plot(r.recall_curve, r.precision_curve, label=f"{name} ({r.metrics['PR-AUC']:.3f})")
    ax.axhline(base_rate, color="k", ls="--", lw=1, label=f"Base rate ({base_rate:.2f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_calibration(results: Dict[str, EvaluationResult]):
    fig, ax = _fig()
    for name, r in results.items():
        ax.plot(r.calib_predicted, r.calib_observed, marker="o", ms=3, label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed default rate", title="Calibration (after calibration)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_cost_curve(curve: pd.DataFrame, t1: float, t2: float):
    fig, ax = _fig()
    ax.plot(curve["threshold"], curve["cost"], color="#35557a")
    ax.axvline(t1, color=RISK_COLOURS["Medium"], ls="--", label=f"t1 = {t1:.2f}")
    ax.axvline(t2, color=RISK_COLOURS["High"], ls="--", label=f"t2 = {t2:.2f}")
    ax.set(xlabel="Threshold", ylabel="Expected cost", title="Cost-based threshold analysis")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_risk_distribution(categories, title: str = "Risk category distribution"):
    counts = pd.Series(list(categories)).value_counts().reindex(list(RISK_LEVELS), fill_value=0)
    fig, ax = _fig(4.6, 3.4)
    bars = ax.bar(counts.index, counts.values, color=[RISK_COLOURS[c] for c in counts.index])
    ax.bar_label(bars, fontsize=8)
    ax.set(title=title, ylabel="Borrowers")
    fig.tight_layout()
    return fig


def plot_pd_histogram(pd_values, t1: Optional[float] = None, t2: Optional[float] = None):
    fig, ax = _fig(4.6, 3.4)
    ax.hist(pd_values, bins=30, color="#35557a")
    if t1:
        ax.axvline(t1, color=RISK_COLOURS["Medium"], ls="--")
    if t2:
        ax.axvline(t2, color=RISK_COLOURS["High"], ls="--")
    ax.set(title="Distribution of default probability", xlabel="Predicted PD", ylabel="Borrowers")
    fig.tight_layout()
    return fig


def plot_importance(importance: pd.Series, top_n: int = 10):
    top = importance.head(top_n)[::-1]
    fig, ax = _fig(5.2, 3.8)
    ax.barh([feature_label(f) for f in top.index], top.values, color="#35557a")
    ax.set(title="Top feature importances", xlabel="Share of total importance")
    fig.tight_layout()
    return fig


def plot_confusion(result: EvaluationResult):
    fig, ax = _fig(3.8, 3.4)
    ax.imshow(result.confusion, cmap="Blues")
    for (i, j), v in np.ndenumerate(result.confusion):
        ax.text(j, i, f"{v:,}", ha="center", va="center", color="black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Not default", "Default"],
           yticklabels=["Not default", "Default"], xlabel="Predicted", ylabel="Actual",
           title=f"Confusion matrix (t = {result.threshold:.2f})")
    fig.tight_layout()
    return fig


def plot_explanation(explanation: pd.DataFrame):
    data = explanation[::-1]
    fig, ax = _fig(5.2, 3.2)
    colours = ["#d64545" if e >= 0 else "#2e9e5b" for e in data["effect"]]
    ax.barh(data["feature"], data["effect"], color=colours)
    ax.axvline(0, color="k", lw=0.8)
    ax.set(title="Main factors for this applicant", xlabel="Effect on default probability")
    fig.tight_layout()
    return fig
