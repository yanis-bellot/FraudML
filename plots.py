"""Graphes d'entraînement et d'évaluation pour la détection de fraude."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve)

COLORS = {"train": "#2563eb", "val": "#f97316", "test": "#16a34a", "base": "#9ca3af"}
plt.rcParams.update({
    "figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold",
})


def _finish(fig, save_path, show):
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
    if show:
        plt.show()
    return fig


def best_threshold(y_true, y_proba, beta: float = 1.0) -> float:
    """Seuil maximisant le F-beta (beta > 1 favorise le rappel). À calculer sur la VALIDATION."""
    p, r, t = precision_recall_curve(y_true, y_proba)
    p, r = p[:-1], r[:-1]
    f = (1 + beta**2) * p * r / np.maximum(beta**2 * p + r, 1e-12)
    return float(t[np.argmax(f)])


def plot_history(history, save_path=None, show=True):
    """Une sous-figure par métrique, courbes train et validation."""
    h = history.history if hasattr(history, "history") else history
    metrics = [k for k in h if not k.startswith("val_")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4), squeeze=False)
    for ax, m in zip(axes[0], metrics):
        epochs = np.arange(1, len(h[m]) + 1)
        ax.plot(epochs, h[m], color=COLORS["train"], lw=2, label="train")
        if f"val_{m}" in h:
            v = np.array(h[f"val_{m}"])
            ax.plot(epochs, v, color=COLORS["val"], lw=2, label="validation")
            best = int(np.argmax(v) if "auc" in m or "acc" in m or "recall" in m
                       or "precision" in m else np.argmin(v))
            ax.scatter(best + 1, v[best], color=COLORS["val"], s=60, zorder=3,
                       edgecolor="white")
        ax.set(title=m, xlabel="epoch")
        ax.legend()
    fig.suptitle("Courbes d'entraînement", fontweight="bold", y=1.02)
    return _finish(fig, save_path, show)


def plot_pr_curves(results: dict, save_path=None, show=True):
    """
    Compare plusieurs modèles : results = {"MLP": (y_true, y_proba), "LogReg": (...)}.
    La ligne pointillée est le niveau d'un classifieur aléatoire (= taux de fraude).
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (y, p) in results.items():
        prec, rec, _ = precision_recall_curve(y, p)
        ap = average_precision_score(y, p)
        ax.plot(rec, prec, lw=2, label=f"{name} (PR-AUC = {ap:.3f})")
    base = np.mean(next(iter(results.values()))[0])
    ax.axhline(base, ls="--", color=COLORS["base"], label=f"aléatoire ({base:.4f})")
    ax.set(title="Courbe précision-rappel", xlabel="Rappel", ylabel="Précision",
           xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="upper right")
    return _finish(fig, save_path, show)


def plot_confusion(y_true, y_proba, threshold=0.5, ax=None, save_path=None, show=True):
    """Matrice de confusion (effectifs et % par ligne) pour un seuil donné."""
    y_pred = (np.asarray(y_proba).ravel() >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(5, 4.2))
    else:
        fig = ax.figure
    pct = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({pct[i, j]:.1%})", ha="center", va="center",
                    color="white" if pct[i, j] > 0.5 else "black", fontsize=11)
    ax.set(title=f"Matrice de confusion (seuil = {threshold:.3f})",
           xticks=[0, 1], yticks=[0, 1], xlabel="Prédit", ylabel="Réel")
    ax.set_xticklabels(["Normal", "Fraude"])
    ax.set_yticklabels(["Normal", "Fraude"])
    return _finish(fig, save_path, show) if own else fig


def plot_threshold_tradeoff(y_true, y_proba, threshold=None, ax=None,
                            save_path=None, show=True):
    """Précision, rappel et F1 en fonction du seuil de décision."""
    p, r, t = precision_recall_curve(y_true, y_proba)
    p, r = p[:-1], r[:-1]
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6, 4.2))
    else:
        fig = ax.figure
    ax.plot(t, p, label="précision", color=COLORS["train"], lw=2)
    ax.plot(t, r, label="rappel", color=COLORS["val"], lw=2)
    ax.plot(t, f1, label="F1", color=COLORS["test"], lw=2, ls="--")
    if threshold is not None:
        ax.axvline(threshold, color="black", ls=":", label=f"seuil = {threshold:.3f}")
    ax.set(title="Compromis précision / rappel selon le seuil",
           xlabel="Seuil", ylim=(0, 1.02))
    ax.legend()
    return _finish(fig, save_path, show) if own else fig


def plot_evaluation(history, y_true, y_proba, threshold=0.5, name="MLP",
                    save_path=None, show=True):
    """Tableau de bord 2x2 : courbes d'entraînement, PR, seuil, matrice de confusion."""
    h = history.history if hasattr(history, "history") else history
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    ax = axes[0, 0]
    for key, color, label in [("loss", COLORS["train"], "train"),
                              ("val_loss", COLORS["val"], "validation")]:
        if key in h:
            ax.plot(np.arange(1, len(h[key]) + 1), h[key], color=color, lw=2, label=label)
    ax.set(title="Loss", xlabel="epoch")
    ax.legend()

    ax = axes[0, 1]
    prec, rec, _ = precision_recall_curve(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)
    ax.plot(rec, prec, color=COLORS["test"], lw=2, label=f"{name} (PR-AUC = {ap:.3f})")
    ax.axhline(np.mean(y_true), ls="--", color=COLORS["base"], label="aléatoire")
    ax.set(title="Courbe précision-rappel (test)", xlabel="Rappel",
           ylabel="Précision", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend()

    plot_threshold_tradeoff(y_true, y_proba, threshold, ax=axes[1, 0], show=False)
    plot_confusion(y_true, y_proba, threshold, ax=axes[1, 1], show=False)
    return _finish(fig, save_path, show)